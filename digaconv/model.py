"""Reconstruction of DiGAConv: oracle guidance, conditional diffusion, DGNet.

The lost implementation cannot be recovered exactly. Encoder channel placement,
kernel-fold broadcast axis, modulation stabilization and initialization are explicit
reconstruction choices; see architecture_notes.md. S3 freezes the entire guidance
path, as stated in the paper. predict() accepts no ground truth.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


def activation():
    return nn.LeakyReLU(0.1, inplace=False)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), activation(),
                                  nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class Downsample(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.body = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(4*incoming, outgoing, 3), activation())

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = max(6, h+h%2)-h, max(6, w+w%2)-w
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode='replicate')
        return self.body(x)


class FeatureEncoder(nn.Module):
    def __init__(self, incoming, width, pool_size, output_dim, pooling='max'):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(incoming, width, 3, padding=1), activation(),
            ResidualConvBlock(width), ResidualConvBlock(width), ResidualConvBlock(width),
            Downsample(width, 2*width), Downsample(2*width, 2*width))
        if pooling not in ['max', 'avg']:
            raise ValueError('Encoder pooling must be max or avg')
        self.pool = (nn.AdaptiveMaxPool2d if pooling == 'max' else nn.AdaptiveAvgPool2d)(pool_size)
        self.projection = nn.Sequential(nn.Linear(2*width*pool_size**2, output_dim), activation())

    def forward(self, x):
        return self.projection(self.pool(self.features(x)).flatten(1))


class DiGAConv(nn.Module):
    def __init__(self, channels, kernel_size=3, modulation='raw'):
        super().__init__()
        if kernel_size % 2 != 1 or modulation not in ['raw', 'residual_tanh']:
            raise ValueError('Odd kernel and raw/residual_tanh modulation required')
        self.channels, self.kernel_size, self.modulation = channels, kernel_size, modulation
        self.weight = nn.Parameter(torch.empty(channels, channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.kaiming_uniform_(self.weight, a=0.1, nonlinearity='leaky_relu')

    def forward(self, x, guidance):
        b, c, h, w = x.shape
        k = self.kernel_size
        if guidance.shape != (b, c*k*k):
            raise ValueError(f'Invalid guidance shape {guidance.shape}, expected {(b,c*k*k)}')
        modulation = guidance.reshape(b, 1, c, k, k)
        if self.modulation == 'residual_tanh':
            modulation = 1 + modulation.tanh()
        weights = (self.weight[None]*modulation).reshape(b*c, c, k, k)
        y = F.conv2d(x.reshape(1, b*c, h, w), weights, self.bias.repeat(b), padding=k//2, groups=b)
        return y.reshape(b, c, h, w)


class GuidedResidualBlock(nn.Module):
    def __init__(self, width, kernel_size, modulation, residual_scale=0.1):
        super().__init__()
        self.conv1, self.conv2 = (DiGAConv(width, kernel_size, modulation) for _ in range(2))
        self.act, self.residual_scale = nn.ReLU(inplace=False), residual_scale

    def forward(self, x, guidance):
        return x + self.residual_scale*self.conv2(self.act(self.conv1(x, guidance)), guidance)


class DGNet(nn.Module):
    def __init__(self, ms_channels=4, width=64, blocks=10, kernel_size=3, modulation='raw', residual_scale=0.1,
                 guidance_rms_limits=None):
        super().__init__()
        dim = width*kernel_size**2
        self.head = nn.Conv2d(ms_channels+1, width, 3, padding=1)
        self.blocks = nn.ModuleList([GuidedResidualBlock(width, kernel_size, modulation, residual_scale) for _ in range(blocks)])
        self.guidance_transforms = nn.ModuleList([nn.Sequential(nn.Linear(dim, dim), activation()) for _ in range(blocks-1)])
        self.tail = nn.Conv2d(width, ms_channels, 3, padding=1)
        if guidance_rms_limits is not None:
            if len(guidance_rms_limits) != blocks or any(not math.isfinite(v) or v <= 0 for v in guidance_rms_limits):
                raise ValueError('One finite positive guidance RMS limit is required per block')
            guidance_rms_limits = tuple(float(v) for v in guidance_rms_limits)
        self.guidance_rms_limits = guidance_rms_limits
        # Identity guidance transforms and zero residual head improve early optimization.
        for transform in self.guidance_transforms:
            nn.init.eye_(transform[0].weight)
            nn.init.zeros_(transform[0].bias)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, lms, pan, guidance):
        x = self.head(torch.cat((lms, pan), 1))
        for i, block in enumerate(self.blocks):
            if i:
                guidance = self.guidance_transforms[i-1](guidance)
            if self.guidance_rms_limits is not None:
                rms = guidance.square().mean(-1, keepdim=True).clamp_min(1e-24).sqrt()
                guidance = guidance * (self.guidance_rms_limits[i] / rms).clamp(max=1)
            x = block(x, guidance)
        return lms + self.tail(x)


class GuidanceDiffusion(nn.Module):
    def __init__(self, guidance_dim, condition_dim, steps=4, schedule='linear'):
        super().__init__()
        self.steps, self.guidance_dim = steps, guidance_dim
        self.denoiser = nn.Sequential(nn.Linear(guidance_dim+condition_dim+1, guidance_dim), activation(), nn.Linear(guidance_dim, guidance_dim), activation())
        if schedule == 'linear':
            beta = torch.linspace(0.1, 0.99, steps)
        elif schedule == 'cosine':
            positions = torch.linspace(0, steps, steps+1, dtype=torch.float64)
            abar = torch.cos((positions/steps+0.008)/1.008*math.pi/2)**2
            abar /= abar[0].clone()
            beta = (1-abar[1:]/abar[:-1]).clamp(1e-6, 0.999).float()
        else:
            raise ValueError(schedule)
        alpha = 1-beta
        abar = alpha.cumprod(0)
        prev = torch.cat((torch.ones(1), abar[:-1]))
        self.register_buffer('alpha_bar', abar)
        self.register_buffer('coefficient_x0', beta*prev.sqrt()/(1-abar))
        self.register_buffer('coefficient_xt', alpha.sqrt()*(1-prev)/(1-abar))

    def reverse(self, x, condition):
        for t in reversed(range(self.steps)):
            time = x.new_full((x.shape[0], 1), (t+1)/self.steps)
            clean = self.denoiser(torch.cat((x, condition, time), 1))
            x = self.coefficient_x0[t]*clean+self.coefficient_xt[t]*x
        return x

    def sample(self, condition, noise=None, generator=None):
        if noise is None:
            noise = torch.randn((condition.shape[0], self.guidance_dim), device=condition.device,
                                dtype=condition.dtype, generator=generator)
        if noise.shape != (condition.shape[0], self.guidance_dim):
            raise ValueError('Incorrect sampling noise shape')
        return self.reverse(noise.to(condition), condition)


class DiGAConvSystem(nn.Module):
    def __init__(self, ms_channels=4, width=64, blocks=10, kernel_size=3,
                 diffusion_steps=4, modulation='raw', residual_scale=0.1, schedule='linear',
                 condition_pool='max', guidance_rms_limits=None,
                 guidance_jitter_std=0.0, guidance_scale_jitter=0.0):
        super().__init__()
        self.ms_channels, self.width, self.guidance_dim = ms_channels, width, width*kernel_size**2
        if guidance_jitter_std < 0 or not 0 <= guidance_scale_jitter < 1:
            raise ValueError('Invalid training-only guidance perturbation')
        self.guidance_jitter_std = guidance_jitter_std
        self.guidance_scale_jitter = guidance_scale_jitter
        self.ssfe = FeatureEncoder(2*ms_channels+1, width, kernel_size, self.guidance_dim)
        self.cgfe = FeatureEncoder(ms_channels+1, width, 1, width, pooling=condition_pool)
        self.dgnet = DGNet(ms_channels, width, blocks, kernel_size, modulation, residual_scale,
                          guidance_rms_limits=guidance_rms_limits)
        self.diffusion = GuidanceDiffusion(self.guidance_dim, width, diffusion_steps, schedule)
        if modulation == 'raw':
            nn.init.constant_(self.ssfe.projection[0].bias, 1.0)
        self.configure_stage('s1')

    def configure_stage(self, stage):
        if stage not in ['s1', 's2', 's3']:
            raise ValueError(stage)
        self.stage = stage
        self.active_modules = {'s1': ['ssfe', 'dgnet'], 's2': ['cgfe', 'diffusion'], 's3': ['dgnet']}[stage]
        for name in ['ssfe', 'cgfe', 'dgnet', 'diffusion']:
            module = getattr(self, name)
            module.requires_grad_(name in self.active_modules)
            module.train(self.training and name in self.active_modules)
        return self

    def train(self, mode=True):
        super().train(mode)
        for name in ['ssfe', 'cgfe', 'dgnet', 'diffusion']:
            if name not in getattr(self, 'active_modules', []):
                getattr(self, name).eval()
        return self

    def _inputs(self, lms, pan):
        if lms.ndim != 4 or lms.shape[1] != self.ms_channels:
            raise ValueError('LMS must be BCHW with the configured spectral bands')
        if pan.shape != (lms.shape[0], 1, *lms.shape[-2:]):
            raise ValueError('PAN must be B1HW, spatially aligned to LMS')

    def encode_guidance(self, lms, pan, gt):
        self._inputs(lms, pan)
        if gt.shape != lms.shape:
            raise ValueError('GT shape mismatch')
        return self.ssfe(torch.cat((gt, lms, pan), 1))

    def oracle(self, lms, pan, gt):
        return self.dgnet(lms, pan, self.encode_guidance(lms, pan, gt))

    def sample_guidance(self, lms, pan, noise=None, generator=None):
        self._inputs(lms, pan)
        condition = self.cgfe(torch.cat((lms, pan), 1))
        return self.diffusion.sample(condition, noise, generator)

    def predict(self, lms, pan, noise=None, generator=None):
        self._inputs(lms, pan)
        # In S3 the guidance network is frozen, both by requires_grad and no_grad.
        if self.stage == 's3':
            with torch.no_grad():
                guidance = self.sample_guidance(lms, pan, noise, generator)
                if self.training:
                    if self.guidance_jitter_std:
                        scale = guidance.square().mean(-1, keepdim=True).clamp_min(1e-24).sqrt()
                        guidance = guidance + self.guidance_jitter_std * scale * torch.randn_like(guidance)
                    if self.guidance_scale_jitter:
                        scale = guidance.new_empty((len(guidance), 1)).uniform_(
                            1 - self.guidance_scale_jitter, 1 + self.guidance_scale_jitter)
                        guidance = guidance * scale
        else:
            guidance = self.sample_guidance(lms, pan, noise, generator)
        return self.dgnet(lms, pan, guidance)

    def diffusion_loss(self, lms, pan, gt, noise=None, generator=None):
        with torch.no_grad():
            target = self.encode_guidance(lms, pan, gt)
        condition = self.cgfe(torch.cat((lms, pan), 1))
        if noise is None:
            noise = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator)
        abar = self.diffusion.alpha_bar[-1]
        noisy = abar.sqrt()*target+(1-abar).sqrt()*noise
        return F.l1_loss(self.diffusion.reverse(noisy, condition), target)

    def forward(self, lms, pan, gt=None, noise=None):
        if self.stage == 's1':
            if gt is None:
                raise ValueError('S1 requires GT; deployment must use predict()')
            return self.oracle(lms, pan, gt)
        if self.stage == 's2':
            if gt is None:
                raise ValueError('S2 requires GT for supervision')
            return self.diffusion_loss(lms, pan, gt, noise)
        return self.predict(lms, pan, noise)
