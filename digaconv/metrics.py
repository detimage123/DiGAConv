"""Per-image pansharpening metrics; Q2n ported from the DLPan MATLAB toolbox.

Hypercomplex algorithm: Garzelli & Nencini 2009; source copies and GPL license
are in third_party/. All public functions take HWC NumPy arrays in raw units.
Unlike the upstream Python translation, no statistics are shared across images.
"""
import math
import numpy as np
from scipy.ndimage import correlate

GF2_TARGETS = {'SAM': 0.6875, 'ERGAS': 0.6241, 'Q2n': 0.9832, 'SCC': 0.9918}


def _conj(a):
    return np.concatenate((a[..., :1], -a[..., 1:]), axis=-1)


def _onion(a, b):
    """Exact multiplication order of onion_mult.m/onion_mult2D.m."""
    n = a.shape[-1]
    if n == 1:
        return a * b
    half = n // 2
    left, right = a[..., :half], _conj(a[..., half:])
    other_left, other_right = b[..., :half], _conj(b[..., half:])
    if n == 2:
        return np.concatenate((left*other_left-other_right*right,
                               left*other_right+other_left*right), axis=-1)
    return np.concatenate((_onion(left, other_left)-_onion(other_right, _conj(right)),
                           _onion(_conj(left), other_right)+_onion(other_left, right)), axis=-1)


def _onions_quality(reference, fused):
    x, y = reference.astype(np.float64).copy(), _conj(fused.astype(np.float64))
    n = x.shape[0] * x.shape[1]
    means, stds = x.mean(axis=(0, 1)), x.std(axis=(0, 1), ddof=1)
    stds = np.where(stds == 0, np.finfo(np.float64).eps, stds)
    x = (x-means)/stds+1
    for band in range(x.shape[-1]):
        sign = 1 if band == 0 else -1
        if means[band] == 0:
            y[..., band] = sign*(sign*y[..., band]-means[band]+1)
        else:
            y[..., band] = sign*((sign*y[..., band]-means[band])/stds[band]+1)
    m1, m2 = x.mean(axis=(0, 1)), y.mean(axis=(0, 1))
    norm1, norm2 = np.linalg.norm(m1), np.linalg.norm(m2)
    denominator = norm1**2+norm2**2
    mean_bias = 2*norm1*norm2/denominator if denominator else 1.0
    factor = n/(n-1)
    variance = factor*((x*x).sum(axis=-1).mean()+(y*y).sum(axis=-1).mean()-denominator)
    if abs(variance) < np.finfo(np.float64).eps:
        result = np.zeros(x.shape[-1])
        result[-1] = mean_bias
        return result
    covariance = factor*(_onion(x, y).mean(axis=(0, 1))-_onion(m1, m2))
    return covariance*mean_bias*2/variance


def q2n(reference, fused, block_size=32, shift=32, quantize=True):
    reference, fused = np.asarray(reference), np.asarray(fused)
    if reference.shape != fused.shape or reference.ndim != 3:
        raise ValueError('Expected matching HWC images')
    h, w, c = reference.shape
    nx, ny = math.ceil(h/shift), math.ceil(w/shift)
    px, py = max(0, (nx-1)*shift+block_size-h), max(0, (ny-1)*shift+block_size-w)
    reference = np.pad(reference, ((0, px), (0, py), (0, 0)), mode='symmetric')
    fused = np.pad(fused, ((0, px), (0, py), (0, 0)), mode='symmetric')
    if quantize:
        # MATLAB uint16 saturates and rounds, unlike NumPy astype(uint16).
        reference = np.floor(np.clip(reference, 0, 65535)+0.5).astype(np.uint16)
        fused = np.floor(np.clip(fused, 0, 65535)+0.5).astype(np.uint16)
    nc = 2**math.ceil(math.log2(c))
    if nc != c:
        reference = np.pad(reference, ((0, 0), (0, 0), (0, nc-c)))
        fused = np.pad(fused, ((0, 0), (0, 0), (0, nc-c)))
    values = []
    for i in range(nx):
        for j in range(ny):
            region = (slice(i*shift, i*shift+block_size), slice(j*shift, j*shift+block_size))
            values.append(np.linalg.norm(_onions_quality(reference[region], fused[region])))
    return float(np.mean(values))


def sam(reference, fused):
    numerator = (reference*fused).sum(axis=-1)
    denominator = np.linalg.norm(reference, axis=-1)*np.linalg.norm(fused, axis=-1)
    valid = denominator > 0
    if not valid.any():
        return float('nan')
    return float(np.rad2deg(np.arccos(np.clip(numerator[valid]/denominator[valid], -1, 1))).mean())


def ergas(reference, fused, ratio=4):
    mse = ((reference-fused)**2).mean(axis=(0, 1))
    mu = reference.mean(axis=(0, 1))
    if np.any(mu == 0):
        return float('nan')
    return float(100/ratio*np.sqrt(np.mean(mse/mu**2)))


def scc(reference, fused):
    """DLPan SCC.m: global cosine of Sobel gradient magnitudes, zero padding."""
    sobel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)
    def gradient(image):
        image = image[1:-1, 1:-1]
        gx = correlate(image, sobel[:, :, None], mode='constant', cval=0)
        gy = correlate(image, sobel.T[:, :, None], mode='constant', cval=0)
        return np.hypot(gx, gy)
    a, b = gradient(reference), gradient(fused)
    denominator = np.linalg.norm(a.ravel())*np.linalg.norm(b.ravel())
    return float(np.sum(a*b)/denominator) if denominator else float('nan')


def evaluate_image(reference, fused, *, ratio=4, crop=0, matlab_crop=False,
                   radiometric_max=1023, clip=True, block_size=32, include_q2n=True):
    reference, fused = np.asarray(reference, np.float64), np.asarray(fused, np.float64)
    if reference.shape != fused.shape:
        raise ValueError(f'Shape mismatch {reference.shape} != {fused.shape}')
    if not np.isfinite(reference).all() or not np.isfinite(fused).all():
        raise ValueError('Non-finite reference or prediction')
    if crop:
        left, right = (crop-1, crop) if matlab_crop else (crop, crop)
        reference, fused = reference[left:-right, left:-right], fused[left:-right, left:-right]
    if min(reference.shape[:2]) < 3:
        raise ValueError('Insufficient image size after boundary crop')
    if clip:
        fused = np.clip(fused, 0, radiometric_max)
    mse = np.mean((reference-fused)**2)
    result = {'SAM': sam(reference, fused), 'ERGAS': ergas(reference, fused, ratio),
              'SCC': scc(reference, fused), 'RMSE': float(np.sqrt(mse)),
              'PSNR': float(10*np.log10(radiometric_max**2/mse)) if mse else float('inf')}
    if include_q2n:
        result['Q2n'] = q2n(reference, fused, block_size, block_size)
    return result


def summarize(rows):
    if not rows:raise ValueError('Cannot summarize an empty evaluation')
    result={}
    for key in rows[0]:
        values=np.asarray([r[key] for r in rows],dtype=np.float64)
        valid=np.isfinite(values)
        if valid.all():
            result[key]={'mean':float(np.mean(values)),
                         'std':float(np.std(values,ddof=1 if len(values)>1 else 0))}
        else:
            # Do not omit failed scenes and report an inflated partial mean.
            result[key]={'mean':None,'std':None,'valid':False,'valid_count':int(valid.sum()),
                         'sample_count':len(values),'invalid_indices':np.flatnonzero(~valid).tolist()}
    return result


def compare_gf2(summary):
    return {key: dict(target=target, measured=summary[key]['mean'],
                      meets_target=bool(summary[key]['mean'] is not None and np.isfinite(summary[key]['mean']) and
                                        (summary[key]['mean'] <= target if key in ['SAM', 'ERGAS'] else summary[key]['mean'] >= target)))
            for key, target in GF2_TARGETS.items()}
