"""Three-stage DiGAConv training, resumable single GPU or torchrun/DDP.

Periodic test scores are reporting only. Checkpoint selection and early stopping
use validation loss. Validation noise is deterministic and independent of GT.
"""
from __future__ import annotations
import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F

from .data import PanDataset, assert_distinct_splits, inspect_h5
from .model import DiGAConvSystem
from .metrics import evaluate_image, summarize
from .monitoring import EarlyStopping, test_metrics
from .serialization import json_ready


def atomic_json(path, value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(json_ready(value),indent=2,allow_nan=False)+'\n')
    os.replace(temporary,path)


def atomic_checkpoint(path, checkpoint):
    path=Path(path)
    temporary=path.with_suffix('.tmp')
    torch.save(checkpoint,temporary)
    os.replace(temporary,path)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class ExponentialAverage:
    def __init__(self, model, decay):
        self.decay, self.steps=decay,0
        self.shadow={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        self.steps+=1
        decay=min(self.decay,(1+self.steps)/(10+self.steps))
        for name,parameter in model.named_parameters():
            if name in self.shadow:self.shadow[name].lerp_(parameter.detach(),1-decay)

    @contextlib.contextmanager
    def apply(self, model):
        backup={}
        with torch.no_grad():
            for name,parameter in model.named_parameters():
                if name in self.shadow:
                    backup[name]=parameter.detach().clone()
                    parameter.copy_(self.shadow[name])
        try:yield
        finally:
            with torch.no_grad():
                for name,parameter in model.named_parameters():
                    if name in backup:parameter.copy_(backup[name])


def cached_batches(dataset, indices, batch_size, device, augment=False):
    if dataset.arrays is None:
        raise ValueError('RAM cache is required')
    source_device=next(iter(dataset.arrays.values())).device
    for start in range(0,len(indices),batch_size):
        index=indices[start:start+batch_size].to(source_device)
        batch={k:v.index_select(0,index).to(device,non_blocking=True) for k,v in dataset.arrays.items() if k in ['gt','lms','pan']}
        if augment:
            turns=random.randrange(4)
            batch={k:torch.rot90(v,turns,[-2,-1]) for k,v in batch.items()}
            if random.random()<0.5:batch={k:v.flip(-1) for k,v in batch.items()}
        yield batch


@torch.no_grad()
def validate(model, dataset, config, device, full_metrics=False):
    model.eval()
    n=min(len(dataset),config.get('validation_limit') or len(dataset))
    generator=torch.Generator(device=device).manual_seed(config['seed']+716)
    total_loss,total_sam,total_ergas,count=0.,0.,0.,0
    supervised_guidance_loss=0.
    image_loss=0.; metric_rows=[]
    for batch in cached_batches(dataset,torch.arange(n),config['validation_batch'],device):
        gt,lms,pan=batch['gt'],batch['lms'],batch['pan']
        b=gt.shape[0]
        if model.stage=='s2':
            supervised_guidance_loss+=model.diffusion_loss(lms,pan,gt,generator=generator).item()*b
            target_guidance=model.encode_guidance(lms,pan,gt)
            # Checkpoint selection uses deployment initialization, never GT-corrupted noise.
            sampled_guidance=model.sample_guidance(lms,pan,generator=generator)
            total_loss+=F.l1_loss(sampled_guidance,target_guidance).item()*b
            pred=model.dgnet(lms,pan,sampled_guidance)
        else:
            pred=model.oracle(lms,pan,gt) if model.stage=='s1' else model.predict(lms,pan,generator=generator)
            total_loss+=(pred-gt).abs().mean().item()*b
        image_loss+=(pred-gt).abs().mean().item()*b
        pred=pred.clamp(0,1).double()
        target=gt.double()
        numerator=(target*pred).sum(1)
        denominator=(target.square().sum(1)*pred.square().sum(1)).sqrt()
        mask=denominator>0
        angles=torch.acos((numerator/denominator.clamp_min(1e-20)).clamp(-1,1))*180/math.pi
        angle_per_image=(angles*mask).flatten(1).sum(1)/mask.flatten(1).sum(1).clamp_min(1)
        errors=(pred-target).square().mean((-1,-2))
        means=target.mean((-1,-2))
        ergas_per_image=25*(errors/means.square().clamp_min(1e-20)).mean(1).sqrt()
        total_sam+=angle_per_image.sum().item()
        total_ergas+=ergas_per_image.sum().item()
        if full_metrics:
            references=target.cpu().numpy().transpose(0,2,3,1)*dataset.scale
            predictions=pred.cpu().numpy().transpose(0,2,3,1)*dataset.scale
            metric_rows.extend(evaluate_image(a,b,radiometric_max=dataset.scale) for a,b in zip(references,predictions))
        count+=b
    result={'loss':total_loss/count,'samples':count,'path':'oracle_gt_diagnostic' if model.stage=='s1' else 'guidance_supervision' if model.stage=='s2' else 'deployment_no_gt'}
    result.update(SAM=total_sam/count,ERGAS=total_ergas/count,image_L1=image_loss/count)
    if metric_rows:result['image_metrics']=summarize(metric_rows)
    if model.stage=='s2':result.update(supervised_corrupted_target_loss=supervised_guidance_loss/count,
                       selection_loss='pure Gaussian generated guidance versus detached target')
    return result


def split_duplicate_audit(train, validation):
    """Exact GT hashes detect identical patches, not geographic scene overlap."""
    hashes=set()
    for sample in train.arrays['gt'].numpy():
        hashes.add(hashlib.sha256(sample.tobytes()).digest())
    duplicates=[i for i,sample in enumerate(validation.arrays['gt'].numpy()) if hashlib.sha256(sample.tobytes()).digest() in hashes]
    return {'train_samples':len(train),'validation_samples':len(validation),
            'exact_duplicate_validation_gt_count':len(duplicates),'duplicate_validation_indices':duplicates,
            'scene_disjointness':'not established by patch hashes; source scene IDs unavailable'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',choices=['s1','s2','s3'],default='s3',
                        help='Return after this stage so the iteration controller can evaluate it')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    world=int(os.environ.get('WORLD_SIZE',1));rank=int(os.environ.get('RANK',0));local_rank=int(os.environ.get('LOCAL_RANK',0))
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for this training run')
    if world>min(2,config.get('max_gpus',2)):raise ValueError('User limit: at most two GPUs')
    device=torch.device('cuda',local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    if world>1:dist.init_process_group('nccl',device_id=device)
    torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    run=args.run_dir.resolve();run.mkdir(parents=True,exist_ok=True)
    def log(message):
        if rank==0:print(now(),message,flush=True)
    def barrier():
        if world>1:dist.barrier()
    if rank==0:
        atomic_json(run/'config.json',config)
        atomic_json(run/'environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'world_size':world,
            'gpu':torch.cuda.get_device_name(device),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'python':os.sys.version,'started_utc':now()})
    assert_distinct_splits(train=config['train_file'],validation=config['validation_file'])
    log('Loading official training/validation data into cache')
    train=PanDataset(config['train_file'],config['sensor'],cache=True)
    validation=PanDataset(config['validation_file'],config['sensor'],cache=True) if rank==0 else None
    train.keys=['gt','lms','pan'];train.arrays={k:v for k,v in train.arrays.items() if k in train.keys}
    if rank==0:
        audit=split_duplicate_audit(train,validation) if config.get('audit_duplicates',False) else {
            'train_samples':len(train),'validation_samples':len(validation),
            'public_split_confirmed_by_author':True,'exact_duplicate_validation_gt_count':None,
            'duplicate_hash_check':'skipped at author request'}
        atomic_json(run/'split_audit.json',audit)
        if audit['exact_duplicate_validation_gt_count']:
            raise RuntimeError('Exact GT patches overlap train/validation; resolve before model selection')
        atomic_json(run/'data_metadata.json',[inspect_h5(config['train_file']),inspect_h5(config['validation_file'])])
    if config.get('cache_device')=='cuda':
        train.to(device)
        if rank==0:validation.to(device)
    test_rr=test_fr=None
    if rank==0 and config.get('test_every',0)>0:
        test_rr=PanDataset(config['test_rr_file'],config['sensor'],cache=config.get('cache_tests',False))
        if config.get('monitor_full_resolution',True):
            test_fr=PanDataset(config['test_fr_file'],config['sensor'],require_gt=False,cache=config.get('cache_tests',False))
    barrier()
    model=DiGAConvSystem(**config['model']).to(device)
    log(f'Parameters={sum(p.numel() for p in model.parameters())}; train={len(train)}; world={world}; global_batch={config["batch_per_gpu"]*world}')
    # Equal sharded lengths keep every rank in the same number of collectives.
    shard_length=math.ceil(len(train)/world)
    total_length=shard_length*world
    resume_path=run/'latest.pt'
    resumed=torch.load(resume_path,map_location=device,weights_only=False) if args.resume and resume_path.exists() else None
    resume_stage=resumed['stage'] if resumed else None
    if resumed is None and config.get('initial_checkpoint'):
        initial=torch.load(config['initial_checkpoint'],map_location=device,weights_only=False)
        model.load_state_dict(initial['model'])
        log(f'Warm starting model weights from {config["initial_checkpoint"]}; optimizers start fresh')
    previous_stage=None
    random.seed(config['seed']+rank)
    torch.manual_seed(config['seed']+rank)
    training_start=time.monotonic()
    for stage,stage_cfg in config['stages'].items():
        stage_dir=run/stage;stage_dir.mkdir(exist_ok=True)
        complete=stage_dir/'complete.json'
        if complete.exists():
            checkpoint=torch.load(stage_dir/'best.pt',map_location=device,weights_only=False)
            model.load_state_dict(checkpoint['model'])
            previous_stage=stage
            log(f'Skipping completed {stage}')
            if stage==args.stop_after:break
            continue
        if previous_stage:
            checkpoint=torch.load(run/previous_stage/'best.pt',map_location=device,weights_only=False)
            model.load_state_dict(checkpoint['model'])
        model.configure_stage(stage).train()
        wrapped=DistributedDataParallel(model,device_ids=[local_rank],broadcast_buffers=False) if world>1 else model
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=stage_cfg['lr'],
                                    weight_decay=stage_cfg.get('weight_decay',config['weight_decay']))
        steps_per_epoch=math.ceil(shard_length/config['batch_per_gpu'])
        total_steps=steps_per_epoch*stage_cfg['epochs']
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total_steps,eta_min=stage_cfg['min_lr'])
        average=ExponentialAverage(model,config.get('ema_decay',0.999))
        begin_epoch,best=0,float('inf')
        early_config={**config.get('early_stopping',{}),**stage_cfg.get('early_stopping',{})}
        early_enabled=early_config.pop('enabled',False)
        early=EarlyStopping(**early_config)
        if resumed and stage==resume_stage:
            model.load_state_dict(resumed['model'])
            optimizer.load_state_dict(resumed['optimizer']);scheduler.load_state_dict(resumed['scheduler'])
            average.shadow={k:v.to(device) for k,v in resumed['ema'].items()}
            average.steps=resumed['ema_steps']
            begin_epoch,best=resumed['epoch']+1,resumed['best_validation_loss']
            if 'early_stopping' in resumed:
                early.load_state_dict(resumed['early_stopping'])
            elif rank==0 and (run/'history.jsonl').exists():
                history={}
                for line in (run/'history.jsonl').read_text().splitlines():
                    row=json.loads(line)
                    if row['stage']==stage and row['epoch']<=begin_epoch and row.get('validation'):
                        history[row['epoch']]=row['validation']['loss']
                for old_epoch,old_loss in sorted(history.items()):early.update(old_loss,old_epoch)
            # A validation-best snapshot may have been saved after latest.pt
            # before a monitoring failure. Preserve it across the rollback.
            if (stage_dir/'best.pt').exists():
                saved_best=torch.load(stage_dir/'best.pt',map_location='cpu',weights_only=False)
                saved_loss=saved_best['validation']['loss']
                if saved_loss<best:
                    best=saved_loss;early.best=min(early.best,saved_loss)
                    log(f'Retaining validation-best {stage} snapshot at epoch {saved_best["epoch"]+1}')
            log(f'Resuming {stage} at epoch {begin_epoch+1}')
        log(f'START {stage}: {stage_cfg["epochs"]} epochs; trainable={model.active_modules}; weight_decay={optimizer.param_groups[0]["weight_decay"]}')
        stopped=False; epochs_completed=begin_epoch
        for epoch in range(begin_epoch,stage_cfg['epochs']):
            epoch_start=time.monotonic()
            generator=torch.Generator().manual_seed(config['seed']+epoch+{'s1':0,'s2':100000,'s3':200000}[stage])
            indices=torch.randperm(len(train),generator=generator)
            if total_length>len(indices):indices=torch.cat((indices,indices[:total_length-len(indices)]))
            indices=indices[rank:total_length:world]
            model.train()
            total_loss=torch.zeros(2,device=device,dtype=torch.float64)
            max_norm=0.
            for batch in cached_batches(train,indices,config['batch_per_gpu'],device,augment=True):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config.get('amp')=='bf16'):
                    output=wrapped(batch['lms'],batch['pan'],batch['gt'])
                    loss=output if stage=='s2' else F.l1_loss(output,batch['gt'])
                    if stage != 's2':
                        gradient_weight=stage_cfg.get('gradient_loss_weight',0)
                        spectral_weight=stage_cfg.get('spectral_loss_weight',0)
                        if gradient_weight:
                            dy=lambda x:x[...,1:,:]-x[...,:-1,:]
                            dx=lambda x:x[...,:,1:]-x[...,:,:-1]
                            loss=loss+gradient_weight*(F.l1_loss(dx(output),dx(batch['gt']))+
                                                       F.l1_loss(dy(output),dy(batch['gt'])))/2
                        if spectral_weight:
                            cosine=F.cosine_similarity(output.float(),batch['gt'].float(),dim=1,eps=1e-8)
                            loss=loss+spectral_weight*(1-cosine).mean()
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite {stage} loss at epoch {epoch+1}')
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],config['grad_clip'],error_if_nonfinite=True)
                max_norm=max(max_norm,float(norm))
                optimizer.step();scheduler.step();average.update(model)
                total_loss[0]+=loss.detach().double()*len(batch['gt']);total_loss[1]+=len(batch['gt'])
            if world>1:dist.all_reduce(total_loss)
            validation_result=None
            periodic=(config.get('test_every',0)>0 and ((epoch+1)%config['test_every']==0 or
                      (resumed is not None and stage==resume_stage and epoch==begin_epoch and config.get('monitor_on_resume',True))))
            full_validation=periodic or (config.get('metric_every',0)>0 and (epoch+1)%config['metric_every']==0)
            should_validate=(epoch+1)%config['validation_every']==0 or epoch+1==stage_cfg['epochs'] or epoch==0 or periodic
            should_stop=False
            if rank==0 and should_validate:
                with average.apply(model):
                    validation_result=validate(model,validation,config,device,full_metrics=full_validation)
                    if validation_result['loss']<best:
                        best=validation_result['loss']
                        atomic_checkpoint(stage_dir/'best.pt',{'model':{k:v.cpu() for k,v in model.state_dict().items()},
                            'model_config':config['model'],'config':config,'stage':stage,'epoch':epoch,'validation':validation_result,
                            'selection':'validation L1; EMA weights; no test data used','saved_utc':now()})
                    early_reached=early.update(validation_result['loss'],epoch+1)
                    should_stop=early_enabled and early_reached
                    if periodic or should_stop or epoch+1==stage_cfg['epochs']:
                        if test_rr is not None:
                            report={'time_utc':now(),'stage':stage,'epoch':epoch+1,'weights':'current EMA',
                                    'selection_uses':'validation loss only',
                                    'test_rr':test_metrics(model,test_rr,device,config['seed'],include_oracle=stage=='s1')}
                            if test_fr is not None and stage!='s1':
                                report['test_fr']=test_metrics(model,test_fr,device,config['seed'],full_resolution=True)
                            report=json_ready(report)
                            monitor_dir=run/'monitoring'/stage;monitor_dir.mkdir(parents=True,exist_ok=True)
                            atomic_json(monitor_dir/f'epoch_{epoch+1:04d}.json',report)
                            with (run/'test_history.jsonl').open('a') as handle:handle.write(json.dumps(report)+'\n')
                            log('PERIODIC_TEST '+json.dumps({'stage':stage,'epoch':epoch+1,
                                'test_rr':report['test_rr']['summary'],
                                'test_fr':report.get('test_fr',{}).get('summary'),
                                'oracle_gt_diagnostic':report['test_rr'].get('oracle_gt_diagnostic',{}).get('summary')}))
                row={'time_utc':now(),'stage':stage,'epoch':epoch+1,'train_loss':float(total_loss[0]/total_loss[1]),
                     'validation':validation_result,'lr':optimizer.param_groups[0]['lr'],'max_gradient_norm':max_norm,
                     'seconds':time.monotonic()-epoch_start,'elapsed_seconds':time.monotonic()-training_start,
                     'early_stopping':dict(enabled=early_enabled,**early.state_dict(),patience=early.patience,
                                           min_delta=early.min_delta,min_epochs=early.min_epochs,triggered=should_stop)}
                with (run/'history.jsonl').open('a') as handle:handle.write(json.dumps(row)+'\n')
                atomic_json(run/'status.json',dict(state='training',**row,best_validation_loss=best))
                log(json.dumps(row))
            stop_flag=torch.tensor(int(should_stop),device=device)
            if world>1:dist.broadcast(stop_flag,src=0)
            stopped=bool(stop_flag.item())
            if rank==0 and ((epoch+1)%config.get('checkpoint_every',10)==0 or epoch+1==stage_cfg['epochs'] or stopped):
                atomic_checkpoint(resume_path,{'model':{k:v.cpu() for k,v in model.state_dict().items()},
                    'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'ema':average.shadow,'ema_steps':average.steps,
                    'stage':stage,'epoch':epoch,'best_validation_loss':best,'config':config,
                    'early_stopping':early.state_dict()})
            barrier()
            epochs_completed=epoch+1
            if stopped:
                log(f'EARLY_STOP {stage} at epoch {epoch+1}; restoring validation-best weights for next stage')
                break
        if rank==0:atomic_json(complete,{'stage':stage,'state':'complete','best_validation_loss':best,'completed_utc':now(),
                                       'early_stopped':stopped,'epochs_completed':epochs_completed})
        barrier()
        previous_stage=stage
        del wrapped,optimizer,scheduler,average
        torch.cuda.empty_cache()
        if stage==args.stop_after:break
    if rank==0:
        if (run/'s3'/'complete.json').exists():
            checkpoint=torch.load(run/'s3'/'best.pt',map_location='cpu',weights_only=False)
            atomic_checkpoint(run/'model_final.pt',checkpoint)
            atomic_json(run/'status.json',{'state':'training_complete','completed_utc':now(),'checkpoint':str(run/'model_final.pt'),
                'test_evaluated':False,'validation':checkpoint['validation'],'elapsed_seconds':time.monotonic()-training_start})
            log('All three training stages completed; final checkpoint fixed before test evaluation.')
        else:
            atomic_json(run/'status.json',{'state':'stage_complete','stage':previous_stage,'completed_utc':now(),
                'checkpoint':str(run/previous_stage/'best.pt'),'elapsed_seconds':time.monotonic()-training_start})
            log(f'Completed through {previous_stage}; returning for stage evaluation.')
    barrier()
    if world>1:dist.destroy_process_group()


if __name__=='__main__':
    main()
