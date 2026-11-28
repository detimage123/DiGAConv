"""DLPan Toolbox 1.0 full-resolution QNR, D_lambda and D_s.

Uses the upstream functions' flag_orig_paper=0 convention: relationships in
upsampled LMS, and PAN bicubic downsampling followed by interp23tap. This is
different from the original-QNR-paper or HQNR/MTF protocols; report the variant.
"""
import math
import numpy as np
from scipy.ndimage import correlate1d

GF2_FULL_TARGETS={'D_lambda':0.0193,'D_s':0.0590,'QNR':0.9229}


def _cubic(x):
    x=np.abs(x)
    return np.where(x<=1,1.5*x**3-2.5*x**2+1,
                    np.where(x<=2,-0.5*x**3+2.5*x**2-4*x+2,0))


def _weights(length,scale):
    output=math.ceil(length*scale)
    width=4/scale if scale<1 else 4
    centers=(np.arange(output)+0.5)/scale-0.5
    left=np.floor(centers-width/2).astype(np.int64)
    index=left[:,None]+np.arange(math.ceil(width)+2)[None,:]
    distance=centers[:,None]-index
    weights=scale*_cubic(distance*scale) if scale<1 else _cubic(distance)
    weights/=weights.sum(1,keepdims=True)
    # MATLAB symmetric padding repeats each boundary pixel.
    index=np.mod(index,2*length)
    index=np.where(index<length,index,2*length-1-index)
    return weights,index


def matlab_bicubic_resize(image,scale):
    """Separable Keys bicubic, half-pixel centers, antialiasing for shrinking."""
    image=np.asarray(image,np.float64)
    if image.ndim!=2 or scale<=0:raise ValueError('Expected 2D image and positive scale')
    wh,ih=_weights(image.shape[0],scale)
    ww,iw=_weights(image.shape[1],scale)
    height=(image[ih,:]*wh[:,:,None]).sum(axis=1)
    return (height[:,iw]*ww[None,:,:]).sum(axis=2)


def interp23tap(image,ratio=4):
    if ratio<1 or ratio!=2**round(math.log2(ratio)):
        raise ValueError('interp23tap requires a power-of-two ratio')
    coefficients=2*np.array([0.5,0.305334091185,0,-0.072698593239,0,0.021809577942,
                             0,-0.005192756653,0,0.000807762146,0,-0.000060081482])
    coefficients=np.concatenate((coefficients[:0:-1],coefficients))
    result=np.asarray(image,np.float64)
    for step in range(round(math.log2(ratio))):
        up=np.zeros((2*result.shape[0],2*result.shape[1]),np.float64)
        offset=1 if step==0 else 0
        up[offset::2,offset::2]=result
        result=correlate1d(correlate1d(up,coefficients,axis=0,mode='wrap'),coefficients,axis=1,mode='wrap')
    return result


def block_uqi(a,b,size=32):
    a,b=np.asarray(a,np.float64),np.asarray(b,np.float64)
    if a.shape!=b.shape or a.ndim!=2:raise ValueError('Matching 2D images required')
    h,w=a.shape
    if h%size or w%size:raise ValueError('QNR image dimensions must be divisible by block size')
    a=a.reshape(h//size,size,w//size,size).transpose(0,2,1,3)
    b=b.reshape(h//size,size,w//size,size).transpose(0,2,1,3)
    ma,mb=a.mean((-1,-2)),b.mean((-1,-2))
    da,db=a-ma[...,None,None],b-mb[...,None,None]
    va,vb=(da*da).mean((-1,-2)),(db*db).mean((-1,-2))
    covariance=(da*db).mean((-1,-2))
    denominator=(va+vb)*(ma*ma+mb*mb)
    if np.any(denominator==0):
        return float('nan')  # Same undefined constant-block case as upstream uqi.
    return float(np.mean(4*covariance*ma*mb/denominator))


def evaluate_full(fused,lms,ms,pan,ratio=4,block_size=32,radiometric_max=1023):
    fused,lms,ms,pan=[np.asarray(x,np.float64) for x in [fused,lms,ms,pan]]
    if pan.ndim==3 and pan.shape[-1]==1:pan=pan[...,0]
    if fused.shape!=lms.shape or fused.shape[:2]!=pan.shape:
        raise ValueError('Fused, LMS and PAN must be aligned at PAN resolution')
    if ms.shape[:2]!=(pan.shape[0]//ratio,pan.shape[1]//ratio):
        raise ValueError('MS must have the configured lower spatial resolution')
    if any(not np.isfinite(x).all() for x in [fused,lms,ms,pan]):raise ValueError('Nonfinite data')
    fused=np.clip(fused,0,radiometric_max)
    bands=fused.shape[-1]
    differences=[]
    for i in range(bands):
        for j in range(i+1,bands):
            differences.append(abs(block_uqi(fused[...,i],fused[...,j],block_size)-
                                   block_uqi(lms[...,i],lms[...,j],block_size)))
    d_lambda=float(np.mean(differences))
    filtered_pan=interp23tap(matlab_bicubic_resize(pan,1/ratio),ratio)
    d_s=float(np.mean([abs(block_uqi(fused[...,i],pan,block_size)-
                           block_uqi(lms[...,i],filtered_pan,block_size)) for i in range(bands)]))
    return {'D_lambda':d_lambda,'D_s':d_s,'QNR':(1-d_lambda)*(1-d_s)}


def compare_gf2_full(summary):
    return {k:{'target':v,'measured':summary[k]['mean'],
                'meets_target':bool(summary[k]['mean'] is not None and np.isfinite(summary[k]['mean']) and
                                   (summary[k]['mean']>=v if k=='QNR' else summary[k]['mean']<=v))}
            for k,v in GF2_FULL_TARGETS.items()}
