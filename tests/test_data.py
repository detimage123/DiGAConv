import h5py
import numpy as np
import torch
from digaconv.data import PanDataset,assert_distinct_splits


def test_h5_cache_normalization_and_alignment(tmp_path):
    path=tmp_path/'tiny.h5'
    base=np.arange(64,dtype=np.float32).reshape(1,1,8,8)
    with h5py.File(path,'w') as f:
        for key,value in {'gt':np.repeat(base,4,axis=1),'lms':np.repeat(base,4,axis=1),
                          'pan':base,'ms':np.repeat(base[:,:,::4,::4],4,axis=1)}.items():f[key]=value
    cached=PanDataset(path,cache=True,augment=True)
    original=cached.arrays['gt'].clone()
    for _ in range(8):
        sample=cached[0]
        torch.testing.assert_close(sample['gt'][0],sample['pan'][0])
        torch.testing.assert_close(sample['lms'],sample['gt'])
    torch.testing.assert_close(cached.arrays['gt'],original)
    direct=PanDataset(path)
    assert direct[0]['gt'].max().item()==torch.tensor(63/1023,dtype=torch.float32).item()
    direct.close()


def test_same_split_file_rejected(tmp_path):
    path=tmp_path/'file.h5';path.touch()
    try:assert_distinct_splits(train=path,validation=path)
    except ValueError:return
    raise AssertionError('Same split file accepted')
