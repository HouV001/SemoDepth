import csv
import os
import random
import time
import numpy as np
import torch
import torch.utils.data
from torch.utils.tensorboard import SummaryWriter
from mambadepth_fusion.data import ZJUDataset
from mambadepth_fusion.model import MambaFusionDepth
from mambadepth_fusion.utils import eval as eval_utils


def train(train_image_paths, train_radar_paths, train_gt_paths, train_sparse_gt_paths,
          val_image_paths=None, val_radar_paths=None, val_sparse_gt_paths=None,
          eval_image_paths=None, eval_radar_paths=None, eval_sparse_gt_paths=None,
          learning_rate=0.0001, num_epochs=60, batch_size=8, n_step_per_summary=50,
          n_step_per_checkpoint=2000, min_depth=0.5, max_depth=80.0, lambda_grad=0.5, lambda_linear=1.0,
          lambda_log=1.0, lambda_sparse=1.0, augment=True,
          resume=None, checkpoint_dirpath='./checkpoints/mambadepth', restore_path='', n_threads=16,
          dataset_class=None, seed=None):
    os.makedirs(checkpoint_dirpath, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    log_path = os.path.join(checkpoint_dirpath, 'results.txt')
    train_csv_path = os.path.join(checkpoint_dirpath, 'training_log.csv')
    eval_csv_path = os.path.join(checkpoint_dirpath, 'test_results.csv')
    val_csv_path = os.path.join(checkpoint_dirpath, 'val_results.csv')
    config_path = os.path.join(checkpoint_dirpath, 'config.txt')
    config = {'learning_rate': learning_rate, 'num_epochs': num_epochs, 'batch_size': batch_size,
              'min_depth': min_depth, 'max_depth': max_depth, 'lambda_grad': lambda_grad,
              'lambda_linear': lambda_linear, 'lambda_log': lambda_log, 'lambda_sparse': lambda_sparse,
              'augment': augment, 'n_train': len(train_gt_paths), 'seed': seed}
    with open(config_path, 'w') as f:
        for k, v in config.items():
            f.write(f'{k}: {v}\n')
    train_csv_fields = ['step', 'epoch', 'loss', 'loss_log', 'loss_linear', 'loss_grad', 'loss_sparse', 'mae_mm', 'lr']
    eval_csv_fields = ['epoch', 'step']
    for max_d in [50, 70, 80]:
        for m in ['mae', 'rmse', 'imae', 'irmse', 'delta1']:
            eval_csv_fields.append(f'{m}_{max_d}')
    if not resume:
        with open(train_csv_path, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=train_csv_fields).writeheader()
        with open(eval_csv_path, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=eval_csv_fields).writeheader()
        with open(val_csv_path, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=eval_csv_fields).writeheader()
    DatasetCls = dataset_class or ZJUDataset
    train_dataset = DatasetCls(train_image_paths, train_radar_paths, train_gt_paths, train_sparse_gt_paths, augment=augment, max_depth=max_depth)

    def _worker_init_fn(worker_id):
        if seed is not None:
            s = seed + worker_id
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
    loader_generator = None
    if seed is not None:
        loader_generator = torch.Generator()
        loader_generator.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=n_threads, drop_last=True, persistent_workers=True, prefetch_factor=4, pin_memory=True, worker_init_fn=_worker_init_fn, generator=loader_generator)
    model = MambaFusionDepth(min_depth=min_depth, max_depth=max_depth, lambda_grad=lambda_grad,
                             lambda_linear=lambda_linear, lambda_log=lambda_log, lambda_sparse=lambda_sparse).to(device)
    if restore_path and os.path.exists(restore_path):
        model.load(restore_path)
        print(f'Loaded weights from {restore_path}')
    n_total = sum((p.numel() for p in model.parameters()))
    n_enc = sum((p.numel() for p in model.get_encoder_params()))
    n_dec = sum((p.numel() for p in model.get_decoder_params()))
    print(f'MambaFusionDepth: {n_total / 1000000.0:.1f}M total ({n_enc / 1000000.0:.1f}M encoder + {n_dec / 1000000.0:.1f}M decoder)')
    print(f'LR: {learning_rate:.0e} | augment={augment}')
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    print(f"Mixed precision: {('bf16' if use_amp else 'disabled')}")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: max(1.0 - epoch // 10 * 0.1, 0.5))
    writer = SummaryWriter(os.path.join(checkpoint_dirpath, 'events'))
    step = 0
    start_epoch = 1
    t0 = time.time()
    best_mae_80 = float('inf')
    best_val_mae_80 = float('inf')
    has_val = val_sparse_gt_paths is not None
    test_best_name = 'model-best-test.pth' if has_val else 'model-best.pth'
    if resume and os.path.exists(resume):
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        step = ckpt['step']
        best_mae_80 = ckpt.get('best_mae_80', float('inf'))
        best_val_mae_80 = ckpt.get('best_val_mae_80', float('inf'))
        print(f'Resumed from {resume}, epoch {start_epoch}, step {step}, best_val_mae={best_val_mae_80:.0f}, best_test_mae={best_mae_80:.0f}')
    for epoch in range(start_epoch, num_epochs + 1):
        model.train()
        epoch_metrics = []
        for batch_data in train_loader:
            image, radar, gt, sparse_gt = [x.to(device, non_blocking=True) for x in batch_data]
            step += 1
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, ld = model.forward_train(image, radar, gt, sparse_gt=sparse_gt)
            if loss.item() == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_metrics.append(ld)
            if step % n_step_per_summary == 0:
                lr_now = optimizer.param_groups[0]['lr']
                for k, v in ld.items():
                    writer.add_scalar(f'train/{k}', v, step)
                elapsed = (time.time() - t0) / 3600
                sparse_str = f" spar={ld['loss_sparse']:.4f}" if ld.get('loss_sparse', 0) > 0 else ''
                print(f"[Ep{epoch} Step{step}] loss={ld['loss']:.4f} log={ld['loss_log']:.4f} lin={ld['loss_linear']:.4f}{sparse_str} mae={ld['mae_mm']:.0f}mm [{elapsed:.1f}h]")
                row = {'step': step, 'epoch': epoch, 'lr': f'{lr_now:.6f}', **{k: f'{v:.6f}' for k, v in ld.items() if k in train_csv_fields}}
                with open(train_csv_path, 'a', newline='') as f:
                    csv.DictWriter(f, fieldnames=train_csv_fields).writerow(row)
            if step % n_step_per_checkpoint == 0:
                if has_val:
                    val_results = evaluate(val_image_paths, val_radar_paths, val_sparse_gt_paths, model=model, device=device, dataset_class=dataset_class, max_depth=max_depth)
                    _log_eval_results(val_results, epoch, step, log_path, val_csv_path, eval_csv_fields, writer, prefix='VAL', tag='val')
                    best_val_mae_80 = _save_if_best(model, val_results, best_val_mae_80, os.path.join(checkpoint_dirpath, 'model-best-val.pth'), log_path, prefix='VAL')
                if eval_sparse_gt_paths is not None:
                    results = evaluate(eval_image_paths, eval_radar_paths, eval_sparse_gt_paths, model=model, device=device, dataset_class=dataset_class, max_depth=max_depth)
                    _log_eval_results(results, epoch, step, log_path, eval_csv_path, eval_csv_fields, writer, prefix='TEST', tag='test')
                    best_mae_80 = _save_if_best(model, results, best_mae_80, os.path.join(checkpoint_dirpath, test_best_name), log_path, prefix='TEST')
                torch.save({'epoch': epoch, 'step': step, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'best_mae_80': best_mae_80, 'best_val_mae_80': best_val_mae_80}, os.path.join(checkpoint_dirpath, f'checkpoint-{step}.pth'))
        scheduler.step()
        if epoch_metrics:
            avg = {k: np.mean([m[k] for m in epoch_metrics]) for k in epoch_metrics[0]}
            print(f"--- Epoch {epoch}/{num_epochs} avg_loss={avg['loss']:.4f} avg_mae={avg['mae_mm']:.0f}mm")
    model.save(os.path.join(checkpoint_dirpath, f'model-{step}.pth'))
    model.save(os.path.join(checkpoint_dirpath, 'model-final.pth'))
    writer.close()
    with open(log_path, 'a') as f:
        f.write(f'\n=== Training complete ===\n')
        if has_val:
            f.write(f'Best VAL MAE_80: {best_val_mae_80:.0f}mm\n')
        f.write(f'Best TEST MAE_80: {best_mae_80:.0f}mm\n')
        f.write(f'Total time: {(time.time() - t0) / 3600:.1f}h\n')
    val_str = f' Best VAL MAE_80={best_val_mae_80:.0f}mm' if has_val else ''
    print(f'\nTraining complete.{val_str} Best TEST MAE_80={best_mae_80:.0f}mm')


def _save_if_best(model, results, best_mae_80, path, log_path, prefix):
    mae_80 = results.get(80, {}).get('mae', float('inf'))
    if not mae_80 < best_mae_80:
        return best_mae_80
    model.save(path)
    msg = f'  *** New best {prefix} MAE_80={mae_80:.0f} -> {os.path.basename(path)} ***'
    with open(log_path, 'a') as f:
        f.write(msg + '\n')
    print(msg)
    return mae_80


def _log_eval_results(results, epoch, step, log_path, csv_path, csv_fields, writer, prefix, tag):
    row = {'epoch': epoch, 'step': step}
    with open(log_path, 'a') as f:
        f.write(f'\n=== Step {step}, Epoch {epoch} [{prefix}] ===\n')
    for max_d in [50, 70, 80]:
        r = results.get(max_d)
        if not r:
            continue
        print(f"  {prefix} {max_d}m: MAE={r['mae']:.0f} RMSE={r['rmse']:.0f} iMAE={r['imae']:.2f} iRMSE={r['irmse']:.2f} d1={r['delta1']:.4f}")
        with open(log_path, 'a') as f:
            f.write(f"  {max_d}m: MAE={r['mae']:.0f} RMSE={r['rmse']:.0f} iMAE={r['imae']:.2f} iRMSE={r['irmse']:.2f} d1={r['delta1']:.4f}\n")
        for m_name in ['mae', 'rmse', 'imae', 'irmse', 'delta1']:
            row[f'{m_name}_{max_d}'] = f'{r[m_name]:.4f}'
            writer.add_scalar(f'{tag}/{m_name}_{max_d}', r[m_name], step)
    with open(csv_path, 'a', newline='') as f:
        csv.DictWriter(f, fieldnames=csv_fields).writerow(row)


def evaluate(image_paths, radar_paths, sparse_gt_paths, model, device=None, dataset_class=None, max_depth=None):
    if device is None:
        device = next(model.parameters()).device
    if max_depth is None and hasattr(model, 'max_d'):
        max_depth = float(model.max_d)
    min_eval = float(getattr(model, 'min_d', 0.5))
    DatasetCls = dataset_class or ZJUDataset
    dataset = DatasetCls(image_paths, radar_paths, sparse_gt_paths, sparse_gt_paths, augment=False, max_depth=max_depth)
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False, num_workers=8, pin_memory=True)
    model.eval()
    range_metrics = {max_d: {'mae': [], 'rmse': [], 'imae': [], 'irmse': [], 'delta1': []} for max_d in [50, 70, 80]}
    for batch_data in loader:
        image, radar, _, sparse_gt = [x.to(device, non_blocking=True) for x in batch_data]
        depth, _ = model.forward_test(image, radar)
        B = depth.shape[0]
        for b in range(B):
            pred_np = depth[b].squeeze().cpu().numpy()
            gt_np = sparse_gt[b].squeeze().cpu().numpy()
            for max_d in [50, 70, 80]:
                p = np.where(np.isnan(pred_np), min_eval, pred_np)
                p = np.where(np.isinf(p), max_d, p)
                p = np.clip(p, min_eval, max_d)
                valid = np.where((gt_np > 0) & (gt_np <= max_d))
                o, g = (p[valid], gt_np[valid])
                if len(o) == 0:
                    continue
                m = range_metrics[max_d]
                m['mae'].append(eval_utils.mean_abs_err(1000 * o, 1000 * g))
                m['rmse'].append(eval_utils.root_mean_sq_err(1000 * o, 1000 * g))
                m['imae'].append(eval_utils.inv_mean_abs_err(0.001 * o, 0.001 * g))
                m['irmse'].append(eval_utils.inv_root_mean_sq_err(0.001 * o, 0.001 * g))
                m['delta1'].append(eval_utils.thr_acc(o, g))
    results = {}
    for max_d in [50, 70, 80]:
        m = range_metrics[max_d]
        results[max_d] = {k: float(np.mean(v)) if len(v) > 0 else float('nan') for k, v in m.items()}
        results[max_d]['n_frames'] = len(m['mae'])
    model.train()
    return results
