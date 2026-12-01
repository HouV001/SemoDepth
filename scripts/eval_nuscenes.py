from __future__ import annotations
import argparse
import os
import sys
import torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from mambadepth_fusion.data import data_utils
from mambadepth_fusion.data.dataset_nuscenes import NuScenesDataset
from mambadepth_fusion.model.depth_net import MambaFusionDepth
from mambadepth_fusion.train.trainer import evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='Path to the trained weights, e.g. model-best.pth')
    p.add_argument('--manifest_dir', default='/path/to/manifest_dir')
    p.add_argument('--max_depth', type=float, default=120.0)
    p.add_argument('--min_depth', type=float, default=0.5)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val_image_file = os.path.join(args.manifest_dir, 'validation/nuscenes/nuscenes_val_image.txt')
    val_radar_file = os.path.join(args.manifest_dir, 'validation/nuscenes/nuscenes_val_radar.txt')
    val_gt_file = os.path.join(args.manifest_dir, 'validation/nuscenes/nuscenes_val_D_gt.txt')
    for f in (val_image_file, val_radar_file, val_gt_file):
        assert os.path.exists(f), f'missing manifest: {f}'
    val_image_paths = data_utils.read_paths(val_image_file)
    val_radar_paths = data_utils.read_paths(val_radar_file)
    val_gt_paths = data_utils.read_paths(val_gt_file)
    print(f'[manifest] {len(val_image_paths)} val samples')
    model = MambaFusionDepth(max_depth=args.max_depth, min_depth=args.min_depth).to(device).eval()
    state = torch.load(args.checkpoint, map_location='cpu')
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'[ckpt] {args.checkpoint}')
    print(f'[ckpt] missing={len(missing)} unexpected={len(unexpected)}')
    results = evaluate(val_image_paths, val_radar_paths, val_gt_paths, model=model, device=device, dataset_class=NuScenesDataset, max_depth=args.max_depth)
    print()
    print('=' * 60)
    print(f' Eval: max_depth={args.max_depth}')
    print('=' * 60)
    for max_d in (50, 70, 80):
        r = results[max_d]
        print(f" {max_d}m: MAE={r['mae']:7.1f} RMSE={r['rmse']:7.1f} iMAE={r['imae']:5.2f} iRMSE={r['irmse']:5.2f} d1={r['delta1']:.4f}")
    print('=' * 60)


if __name__ == '__main__':
    main()
