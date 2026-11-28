"""PanCollection HDF5 loading with explicit sensor scales and aligned augmentation."""
from pathlib import Path
import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

SENSORS = {'gf2': {'bands': 4, 'radiometric_max': 1023},
           'qb': {'bands': 4, 'radiometric_max': 2047},
           'wv3': {'bands': 8, 'radiometric_max': 2047}}


class PanDataset(Dataset):
    """Verified distribution is NCHW. Refuse ambiguous automatic axis guessing."""
    def __init__(self, path, sensor='gf2', augment=False, cache=False, require_gt=True):
        self.path = str(Path(path).resolve())
        self.sensor, self.augment = sensor, augment
        self.scale = SENSORS[sensor]['radiometric_max']
        self.handle, self.pid, self.arrays = None, None, None
        with h5py.File(self.path, 'r') as file:
            self.keys = [k for k in ['gt', 'lms', 'pan', 'ms'] if k in file]
            required = ['lms', 'pan']+(['gt'] if require_gt else [])
            if not all(k in file for k in required):
                raise ValueError(f'Missing keys {required} in {self.path}')
            self.shapes = {k: list(file[k].shape) for k in self.keys}
            self.length = file['lms'].shape[0]
            for k in self.keys:
                shape = file[k].shape
                if len(shape) != 4 or shape[0] != self.length or shape[1] != (1 if k == 'pan' else SENSORS[sensor]['bands']):
                    raise ValueError(f'Expected NCHW data, found {k}: {shape}')
            if file['pan'].shape[-2:] != file['lms'].shape[-2:]:
                raise ValueError('LMS and PAN resolutions do not match')
            if require_gt and file['gt'].shape != file['lms'].shape:
                raise ValueError('GT and LMS shapes do not match')
            if cache:
                self.arrays = {k: torch.from_numpy(np.asarray(file[k][:], dtype=np.float32)/self.scale) for k in self.keys}

    def _file(self):
        if self.handle is None or self.pid != os.getpid():
            self.close()
            self.handle, self.pid = h5py.File(self.path, 'r'), os.getpid()
        return self.handle

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.arrays is None:
            sample = {k: torch.from_numpy(np.asarray(self._file()[k][index], np.float32)/self.scale) for k in self.keys}
        else:
            sample = {k: v[index] for k, v in self.arrays.items()}
        if self.augment:
            rotate = int(torch.randint(4, ()).item())
            flip = bool(torch.randint(2, ()).item())
            sample = {k: torch.rot90(v, rotate, [-2, -1]) for k, v in sample.items()}
            if flip:sample = {k: v.flip(-1) for k,v in sample.items()}
        return sample

    def to(self, device, keys=('gt', 'lms', 'pan')):
        if self.arrays is None:
            raise ValueError('Use cache=True before transferring a dataset')
        self.arrays = {k: v.to(device) for k, v in self.arrays.items() if k in keys}
        self.keys = list(self.arrays)
        return self

    def batches(self, batch_size, shuffle=False, augment=False, limit=None, generator=None):
        if self.arrays is None:
            raise ValueError('Batched iterator requires cache=True')
        n = len(self) if limit is None else min(limit, len(self))
        device = next(iter(self.arrays.values())).device
        # Draw only from the explicitly designated training/validation file.
        order = torch.randperm(n, device=device, generator=generator) if shuffle else torch.arange(n, device=device)
        for start in range(0, n, batch_size):
            indices = order[start:start+batch_size]
            batch = {k: v.index_select(0, indices) for k,v in self.arrays.items()}
            if augment:
                rotation = int(torch.randint(4, (), device=device).item())
                batch = {k: torch.rot90(v, rotation, [-2,-1]) for k,v in batch.items()}
                if torch.rand((), device=device).item() < 0.5:
                    batch = {k:v.flip(-1) for k,v in batch.items()}
            yield batch

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['handle'], state['pid'] = None, None
        return state

    def __del__(self):
        try:self.close()
        except Exception:pass


def inspect_h5(path):
    with h5py.File(path, 'r') as file:
        return {'path': str(Path(path).resolve()), 'datasets': {
            k: {'shape': list(v.shape), 'dtype': str(v.dtype),
                'first_sample_min': float(v[0].min()), 'first_sample_max': float(v[0].max())}
            for k,v in file.items() if isinstance(v,h5py.Dataset)}}


def assert_distinct_splits(**paths):
    names = list(paths)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            if os.path.samefile(paths[a], paths[b]):
                raise ValueError(f'{a} and {b} use the same physical file')
