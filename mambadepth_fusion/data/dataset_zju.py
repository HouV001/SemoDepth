import os
import torch.utils.data
import numpy as np
from PIL import Image

def load_depth_png(path):
    z = np.array(Image.open(path), dtype=np.float32) / 256.0
    z[z <= 0] = 0.0
    return z

def load_image(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)

def _try_npy(png_path, loader_fn):
    npy_path = png_path.replace('/image/', '/image_npy/').replace('/radar_png/', '/radar_npy/').replace('/gt/', '/gt_npy/').replace('/gt_interp/', '/gt_interp_npy/').replace('.png', '.npy')
    if os.path.exists(npy_path):
        return np.load(npy_path)
    return loader_fn(png_path)

class ZJUDataset(torch.utils.data.Dataset):

    def __init__(self, image_paths, radar_paths, gt_paths, sparse_gt_paths, augment=False, max_depth=None):
        self.n_sample = len(image_paths)
        assert all((len(p) == self.n_sample for p in [radar_paths, gt_paths, sparse_gt_paths]))
        self.image_paths = image_paths
        self.radar_paths = radar_paths
        self.gt_paths = gt_paths
        self.sparse_gt_paths = sparse_gt_paths
        self.augment = augment
        self.max_depth = max_depth

    def __getitem__(self, index):
        image = _try_npy(self.image_paths[index], load_image)
        radar = _try_npy(self.radar_paths[index], load_depth_png)
        gt = _try_npy(self.gt_paths[index], load_depth_png)
        sparse_gt = _try_npy(self.sparse_gt_paths[index], load_depth_png)
        if image.shape[0] == 720:
            y0, y1 = (720 // 3, 720 // 4 * 3)
            image = image[y0:y1, :, :]
            radar = radar[y0:y1, :]
            gt = gt[y0:y1, :]
            sparse_gt = sparse_gt[y0:y1, :]
        if self.max_depth is not None:
            radar = np.clip(radar, 0, self.max_depth)
        if self.augment and np.random.rand() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1, :])
            radar = np.ascontiguousarray(radar[:, ::-1])
            gt = np.ascontiguousarray(gt[:, ::-1])
            sparse_gt = np.ascontiguousarray(sparse_gt[:, ::-1])
        return (image.astype(np.float32), radar.astype(np.float32), gt.astype(np.float32), sparse_gt.astype(np.float32))

    def __len__(self):
        return self.n_sample
