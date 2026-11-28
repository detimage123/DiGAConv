"""Reduced/full-resolution evaluation with saved per-image predictions and metrics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.io import savemat

from .data import PanDataset, SENSORS, inspect_h5
from .metrics import evaluate_image, summarize, compare_gf2
from .full_metrics import evaluate_full, compare_gf2_full
from .model import DiGAConvSystem
from .train import atomic_json
from .serialization import json_ready
from .inference import predict_tiled


@torch.inference_mode()
def predict_tta(model, lms, pan, seed, tta='none', gt=None, tile_size=0, tile_stride=32, tile_batch=32):
    rotations=range(4) if tta=='x8' else [0]
    flips=[False,True] if tta=='x8' else [False]
    predictions=[]
    # Same documented noise seed for each view; never choose a seed using GT.
    for flip in flips:
        for turns in rotations:
            a,b=torch.rot90(lms,turns,[-2,-1]),torch.rot90(pan,turns,[-2,-1])
            if flip:a,b=a.flip(-1),b.flip(-1)
            generator=torch.Generator(device=lms.device).manual_seed(seed)
            if gt is None:
                result=(predict_tiled(model,a,b,generator,tile_size,tile_stride,tile_batch)
                        if tile_size else model.predict(a,b,generator=generator))
            else:
                reference=torch.rot90(gt,turns,[-2,-1])
                if flip:reference=reference.flip(-1)
                result=model.oracle(a,b,reference)
            if flip:result=result.flip(-1)
            predictions.append(torch.rot90(result,-turns,[-2,-1]))
    return torch.stack(predictions).mean(0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--sensor',choices=SENSORS,default='gf2')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tta',choices=['none','x8'],default='none')
    parser.add_argument('--seed',type=int,default=20261126)
    parser.add_argument('--tile-size',type=int,default=0,help='Local-guidance tile size; zero preserves whole-image inference')
    parser.add_argument('--tile-stride',type=int,default=32)
    parser.add_argument('--tile-batch',type=int,default=32)
    parser.add_argument('--baseline',action='store_true',help='Evaluate input LMS instead of a trained model')
    parser.add_argument('--full-resolution',action='store_true',help='Evaluate full-resolution QNR, D_lambda and D_s without GT')
    parser.add_argument('--oracle',action='store_true',help='S1 GT-guided diagnostic only; never deployment inference')
    args=parser.parse_args()
    if args.oracle and (args.full_resolution or args.baseline):parser.error('--oracle requires reduced-resolution S1 checkpoint evaluation')
    if args.oracle and args.tile_size:parser.error('Tiled oracle diagnostics are not supported')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Full precision final reporting, independent of training's AMP setting.
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    dataset=PanDataset(args.data,args.sensor,require_gt=not args.full_resolution)
    model=None;checkpoint_info={}
    if not args.baseline:
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        model=DiGAConvSystem(**checkpoint['model_config']).to(device)
        model.load_state_dict(checkpoint['model'])
        if args.oracle and checkpoint.get('stage')!='s1':parser.error('--oracle is restricted to S1 checkpoints')
        model.configure_stage('s1' if args.oracle else 's3').eval()
        checkpoint_info={'path':str(args.checkpoint.resolve()),
                         'selected_stage':checkpoint.get('stage'),'selected_epoch':checkpoint.get('epoch',-1)+1,
                         'selected_using':checkpoint.get('selection'),'model_config':checkpoint['model_config']}
    results={0:[],21:[]};full_results=[];predictions=[];elapsed=[]
    for index in range(len(dataset)):
        sample=dataset[index]
        lms,pan=sample['lms'][None].to(device),sample['pan'][None].to(device)
        start=time.monotonic()
        with torch.inference_mode():
            oracle_gt=sample['gt'][None].to(device) if args.oracle else None
            predicted=lms if args.baseline else predict_tta(model,lms,pan,args.seed+index,args.tta,gt=oracle_gt,
                tile_size=args.tile_size,tile_stride=args.tile_stride,tile_batch=args.tile_batch)
        if device.type=='cuda':torch.cuda.synchronize()
        elapsed.append(time.monotonic()-start)
        predicted=predicted[0].float().cpu().numpy().transpose(1,2,0)*dataset.scale
        predictions.append(predicted)
        savemat(args.output/f'prediction_{index+1:02d}.mat',{'sr':predicted},do_compression=True)
        if not args.full_resolution:
            reference=sample['gt'].numpy().transpose(1,2,0)*dataset.scale
            for crop in results:
                metrics=evaluate_image(reference,predicted,crop=crop,matlab_crop=(crop==21),radiometric_max=dataset.scale)
                results[crop].append(metrics)
            print(f'IMAGE {index+1}/{len(dataset)} {json.dumps(json_ready(results[0][-1]))}',flush=True)
        else:
            full_metrics=evaluate_full(predicted,sample['lms'].numpy().transpose(1,2,0)*dataset.scale,
                sample['ms'].numpy().transpose(1,2,0)*dataset.scale,
                sample['pan'].numpy().transpose(1,2,0)*dataset.scale,radiometric_max=dataset.scale)
            full_results.append(full_metrics)
            print(f'FULL IMAGE {index+1}/{len(dataset)} {json.dumps(json_ready(full_metrics))}',flush=True)
    np.savez_compressed(args.output/'predictions.npz',predictions=np.stack(predictions))
    report={'dataset':inspect_h5(args.data),'checkpoint':checkpoint_info,'seed':args.seed,'tta':args.tta,
            'baseline':args.baseline,'oracle_gt_diagnostic':args.oracle,
            'inference_path':'oracle_gt_diagnostic' if args.oracle else 'deployment_no_gt',
            'inference_seconds_per_image':elapsed,
            'protocol':{'radiometric_max':dataset.scale,'prediction_clip':[0,dataset.scale],
                        'q2n':'DLPan MATLAB port, uint16 rounding, 32x32 blocks and shift',
                        'SCC':'DLPan Sobel gradient magnitude cosine',
                        'crop21':'MATLAB 21:end-21 indexing: remove 20 top/left and 21 bottom/right',
                        'paper_split_equivalence':'Author confirmed public fixed PanCollection split'},
            'reference_metrics_available':not args.full_resolution}
    report['protocol']['spatial_inference']={'mode':'local_guidance_overlap' if args.tile_size else 'whole_image',
        'tile_size':args.tile_size,'stride':args.tile_stride if args.tile_size else None,
        'noise':'one fixed vector per image, shared across local windows'}
    if not args.full_resolution:
        report['protocols']={str(crop):{'per_image':rows,'summary':summarize(rows)} for crop,rows in results.items()}
        if args.sensor=='gf2':
            report['paper_target_comparison']={str(crop):compare_gf2(summarize(rows)) for crop,rows in results.items()}
            report['paper_target_comparison_note']='Public fixed split confirmed by the author; crop and TTA settings are reported explicitly.'
    else:
        report['no_reference_metrics_available']=True
        report['protocol']['full_resolution']='DLPan Toolbox 1.0 QNR (flag_orig_paper=0), 32x32 blocks, bicubic AA + interp23tap PAN filtering'
        report['protocols']={'full_resolution':{'per_image':full_results,'summary':summarize(full_results)}}
        if args.sensor=='gf2':report['paper_target_comparison']=compare_gf2_full(summarize(full_results))
    atomic_json(args.output/'metrics.json',report)
    print(json.dumps({k:v['summary'] for k,v in report.get('protocols',{}).items()},indent=2),flush=True)


if __name__=='__main__':main()
