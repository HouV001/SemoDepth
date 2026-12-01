import argparse
import datetime
import os
from mambadepth_fusion.data import NuScenesDataset, data_utils
from mambadepth_fusion.train import train


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest_dir', type=str, default=os.environ.get('NUSCENES_MANIFEST_DIR', '/path/to/manifest_dir'))
    p.add_argument('--log_root', type=str, default=os.environ.get('NUSCENES_LOG_ROOT', '/path/to/nuScenes_derived/log/mambadepth'))
    p.add_argument('--lr', type=float, default=0.0001)
    p.add_argument('--epochs', type=int, default=50, help="Matches TacoDepth's 50-epoch schedule.")
    p.add_argument('--batch_size', type=int, default=12)
    p.add_argument('--lambda_grad', type=float, default=0.5, help='Gradient-matching weight on main target (D_acc). Default 0.5 on the cleaned 160-sweep manifest.')
    p.add_argument('--lambda_linear', type=float, default=1.0, help='Huber weight on main target (D_acc).')
    p.add_argument('--lambda_log', type=float, default=1.0, help='Log-space L1 weight on sparse anchor (D_gt).')
    p.add_argument('--lambda_sparse', type=float, default=1.0, help="Linear-meter L1 weight on sparse anchor (D_gt).")
    p.add_argument('--max_depth', type=float, default=120.0, help='Model-internal depth ceiling (meters). Decoupled from eval, which is fixed at {50, 70, 80} m. Default 120 m on nuScenes to keep the ~15%% of radar points at 80-120 m from being clipped into a false wall.')
    p.add_argument('--min_depth', type=float, default=0.5, help='Model-internal depth floor (meters).')
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--seed', type=int, default=None, help='Seed every RNG (Python, NumPy, PyTorch CPU+CUDA, DataLoader workers) for reproducible runs.')
    return p.parse_args()


def main():
    args = _parse_args()
    train_image_file = os.path.join(args.manifest_dir, 'training/nuscenes/nuscenes_train_image.txt')
    train_gt_file = os.path.join(args.manifest_dir, 'training/nuscenes/nuscenes_train_D_gt.txt')
    train_gt_acc_file = os.path.join(args.manifest_dir, 'training/nuscenes/nuscenes_train_D_acc_160clean.txt')
    val_image_file = os.path.join(args.manifest_dir, 'validation/nuscenes/nuscenes_val_image.txt')
    val_gt_file = os.path.join(args.manifest_dir, 'validation/nuscenes/nuscenes_val_D_gt.txt')
    train_radar_file = os.path.join(args.manifest_dir, 'training/nuscenes/nuscenes_train_radar.txt')
    val_radar_file = os.path.join(args.manifest_dir, 'validation/nuscenes/nuscenes_val_radar.txt')
    train_image_paths = data_utils.read_paths(train_image_file)
    train_radar_paths = data_utils.read_paths(train_radar_file)
    train_gt_acc_paths = data_utils.read_paths(train_gt_acc_file)
    train_gt_paths = data_utils.read_paths(train_gt_file)
    val_image_paths = data_utils.read_paths(val_image_file)
    val_radar_paths = data_utils.read_paths(val_radar_file)
    val_gt_paths = data_utils.read_paths(val_gt_file)
    print(f'Train: {len(train_image_paths)} samples')
    print(f'Val:   {len(val_image_paths)} samples')
    ts = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    exp_name = f'semodepth_ns_d{int(args.max_depth)}_{ts}'
    train(
        train_image_paths=train_image_paths,
        train_radar_paths=train_radar_paths,
        train_gt_paths=train_gt_acc_paths,
        train_sparse_gt_paths=train_gt_paths,
        eval_image_paths=val_image_paths,
        eval_radar_paths=val_radar_paths,
        eval_sparse_gt_paths=val_gt_paths,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lambda_grad=args.lambda_grad,
        lambda_linear=args.lambda_linear,
        lambda_log=args.lambda_log,
        lambda_sparse=args.lambda_sparse,
        resume=args.resume,
        augment=False,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        checkpoint_dirpath=os.path.join(args.log_root, exp_name),
        dataset_class=NuScenesDataset,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
