#!/usr/bin/env python3
"""Train three stages and evaluate; defaults to GF2, also accepts QB/WV3 configs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/gf2_accepted.json')
    parser.add_argument('--run-dir',default='runs/gf2')
    parser.add_argument('--devices',default='0')
    parser.add_argument('--tta',choices=['none','x8'],default='x8')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    config=json.loads(Path(args.config).read_text())
    inference_seed=config.get('protocol',{}).get('inference_seed',config['seed'])
    run=Path(args.run_dir);run.mkdir(parents=True,exist_ok=True)
    def status(**kwargs):
        temp=run/'pipeline_status.tmp'
        temp.write_text(json.dumps(dict(updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs),indent=2))
        os.replace(temp,run/'pipeline_status.json')
    required=[config[k] for k in ['train_file','validation_file','test_rr_file','test_fr_file']]
    missing=[p for p in required if not Path(p).exists()]
    if missing:
        status(state='missing_data',missing=missing)
        raise FileNotFoundError('Download the dataset before training. Missing: '+', '.join(missing))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=args.devices,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    def execute(command,event,**extra):
        status(state=event,command=command,**extra)
        try:subprocess.run(command,env=env,check=True)
        except Exception as error:
            status(state='failed',event=event,command=command,error=str(error))
            raise
    count=len(args.devices.split(','))
    if count>2:raise ValueError('User limit: at most two GPUs')
    launcher=([sys.executable,'-m','digaconv.train'] if count==1 else
              [sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={count}','-m','digaconv.train'])
    command=launcher+['--config',args.config,'--run-dir',str(run),'--resume']
    print('Starting:',command,flush=True)
    execute(command,'training',devices=args.devices,tta_preselected=args.tta)
    checkpoint=run/'model_final.pt'
    env['CUDA_VISIBLE_DEVICES']=args.devices.split(',')[0]
    command=[sys.executable,'-m','digaconv.evaluate','--checkpoint',str(checkpoint),'--data',config['test_rr_file'],
             '--sensor',config['sensor'],'--output',str(run/'test_rr'),'--tta',args.tta,'--seed',str(inference_seed)]
    execute(command,'evaluating_fixed_checkpoint')
    command=[sys.executable,'-m','digaconv.evaluate','--checkpoint',str(checkpoint),'--data',config['test_fr_file'],
             '--sensor',config['sensor'],'--output',str(run/'test_fr'),'--full-resolution','--tta',args.tta,'--seed',str(inference_seed)]
    execute(command,'evaluating_full_resolution')
    status(state='finished',metrics=str(run/'test_rr'/'metrics.json'),full_metrics=str(run/'test_fr'/'metrics.json'),checkpoint=str(checkpoint))
    print('Training and reduced/full-resolution evaluation completed.',flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
