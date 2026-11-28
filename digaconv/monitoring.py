"""Validation-only early stopping and periodic test reporting."""
from dataclasses import dataclass

import torch

from .metrics import evaluate_image, summarize
from .full_metrics import evaluate_full


@dataclass
class EarlyStopping:
    patience: int = 10
    min_delta: float = 1e-5
    min_epochs: int = 0
    best: float = float('inf')
    bad_checks: int = 0

    def update(self, validation_loss, epoch):
        if validation_loss < self.best-self.min_delta:
            self.best = float(validation_loss)
            self.bad_checks = 0
        else:
            self.bad_checks += 1
        return epoch >= self.min_epochs and self.bad_checks >= self.patience

    def state_dict(self):
        return {'best': self.best, 'bad_checks': self.bad_checks}

    def load_state_dict(self, state):
        self.best = state['best']
        self.bad_checks = state['bad_checks']


@torch.inference_mode()
def test_metrics(model, dataset, device, seed, full_resolution=False, include_oracle=False):
    """Current EMA, fixed noise, no TTA. Returned values never select weights."""
    model.eval()
    rows, oracle_rows = [], []
    for index in range(len(dataset)):
        sample = dataset[index]
        lms, pan = sample['lms'][None].to(device), sample['pan'][None].to(device)
        generator = torch.Generator(device=device).manual_seed(seed+index)
        prediction = model.predict(lms, pan, generator=generator)
        def hwc(tensor):
            return tensor.detach().float().cpu().numpy().transpose(1, 2, 0)*dataset.scale
        fused = hwc(prediction[0])
        if full_resolution:
            rows.append(evaluate_full(fused, hwc(sample['lms']), hwc(sample['ms']),
                                      hwc(sample['pan']), radiometric_max=dataset.scale))
        else:
            reference = hwc(sample['gt'])
            rows.append(evaluate_image(reference, fused, radiometric_max=dataset.scale))
            if include_oracle:
                oracle = model.oracle(lms, pan, sample['gt'][None].to(device))
                oracle_rows.append(evaluate_image(reference, hwc(oracle[0]), radiometric_max=dataset.scale))
    result = {'samples': len(rows), 'path': 'deployment_no_gt', 'tta': 'none',
              'seed': seed, 'crop': 0, 'summary': summarize(rows), 'per_image': rows}
    if oracle_rows:
        result['oracle_gt_diagnostic'] = {'summary': summarize(oracle_rows), 'per_image': oracle_rows}
    return result
