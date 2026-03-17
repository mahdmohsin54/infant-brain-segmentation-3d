"""
Training loop for iSeg-2019 segmentation.
- Resume from checkpoint for chunked training
- Time-limit safety: auto-saves before SLURM kills the job
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import Config
from dataset import ISeg2019Dataset, ISeg2019InferenceDataset
from model import AttentionUNet3D, count_parameters
from losses import DiceCELoss, DeepSupervisionLoss
from utils import dice_score, sliding_window_inference, save_checkpoint, load_checkpoint


def get_lr_scheduler(optimizer, cfg: Config, steps_per_epoch: int):
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    total_steps = cfg.epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def validate(model, val_dataset, cfg, device):
    model.eval()
    all_scores = []

    for subject in val_dataset.subjects:
        if subject["label"] is None:
            continue
        pred = sliding_window_inference(
            model=model, image=subject["image"],
            patch_size=cfg.infer_patch_size, overlap=cfg.infer_overlap,
            device=device, use_gaussian=cfg.use_gaussian_weighting,
            num_classes=cfg.num_classes,
        )
        scores = dice_score(pred, subject["label"], cfg.num_classes)
        all_scores.append(scores)
        print(f"  {subject['name']}: CSF={scores['CSF']:.4f}  GM={scores['GM']:.4f}  "
              f"WM={scores['WM']:.4f}  Mean={scores['mean']:.4f}")

    if not all_scores:
        return {"mean": 0.0}
    return {key: np.mean([s[key] for s in all_scores]) for key in all_scores[0]}


def train(cfg: Config, resume_from: str = None, time_limit_minutes: float = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_start_time = time.time()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    aug_config = {
        "flip_prob": cfg.aug_flip_prob,
        "intensity_shift": cfg.aug_intensity_shift,
        "intensity_scale": cfg.aug_intensity_scale,
        "gaussian_noise_std": cfg.aug_gaussian_noise_std,
    }

    train_dataset = ISeg2019Dataset(
        data_dir=cfg.preprocessed_dir, subject_ids=cfg.train_only_subject_ids,
        patch_size=cfg.patch_size, num_patches_per_volume=cfg.num_patches_per_volume,
        foreground_ratio=cfg.foreground_ratio, augment=True, aug_config=aug_config,
    )
    val_dataset = ISeg2019InferenceDataset(
        data_dir=cfg.preprocessed_dir, subject_ids=cfg.val_subject_ids,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=True,
    )

    model = AttentionUNet3D(
        in_channels=cfg.in_channels, num_classes=cfg.num_classes,
        base_filters=cfg.base_filters, use_attention=cfg.use_attention,
        use_deep_supervision=cfg.use_deep_supervision, dropout=cfg.dropout_rate,
    ).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    base_loss = DiceCELoss(num_classes=cfg.num_classes, dice_weight=cfg.dice_weight, ce_weight=cfg.ce_weight)
    if cfg.use_deep_supervision:
        criterion = DeepSupervisionLoss(base_loss, weights=list(cfg.ds_weights))
    else:
        criterion = base_loss

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = get_lr_scheduler(optimizer, cfg, len(train_loader))
    scaler = GradScaler()

    # ── Resume ─────────────────────────────────────────────────────
    start_epoch = 1
    best_dice = 0.0
    global_step = 0

    if resume_from and os.path.exists(resume_from):
        print(f"\n*** Resuming from: {resume_from}")
        loaded_epoch, loaded_metrics, loaded_step, loaded_best = load_checkpoint(
            model, resume_from, device, optimizer, scaler
        )
        start_epoch = loaded_epoch + 1
        global_step = loaded_step
        best_dice = loaded_best
        for _ in range(global_step):
            scheduler.step()
        print(f"  Epoch {start_epoch}, step={global_step}, best_dice={best_dice:.4f}")
    elif resume_from:
        print(f"  Checkpoint not found, training from scratch.")

    writer = SummaryWriter(cfg.log_dir)

    if time_limit_minutes:
        print(f"\n⏱  Time limit: {time_limit_minutes:.0f} minutes")
    print(f"Training epochs {start_epoch}→{cfg.epochs}")
    print(f"  Batch={cfg.batch_size}, Patch={cfg.patch_size}, Patches/vol={cfg.num_patches_per_volume}\n")

    time_limit_hit = False

    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for batch_idx, (images, labels) in enumerate(pbar):
            if time_limit_minutes:
                if (time.time() - train_start_time) / 60.0 >= time_limit_minutes:
                    print(f"\n⏱  Time limit hit at epoch {epoch}, batch {batch_idx}.")
                    time_limit_hit = True
                    break

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

            if global_step % 50 == 0:
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)

        if time_limit_hit:
            save_checkpoint(
                model, optimizer, epoch - 1, {"loss": epoch_loss / max(batch_idx, 1)},
                os.path.join(cfg.checkpoint_dir, "resume_checkpoint.pth"),
                scaler=scaler, global_step=global_step, best_dice=best_dice,
            )
            writer.close()
            print(f"  Saved resume_checkpoint.pth ({(time.time()-train_start_time)/60:.1f} min)")
            return

        avg_loss = epoch_loss / max(len(train_loader), 1)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{cfg.epochs}  loss={avg_loss:.4f}  time={elapsed:.1f}s")
        writer.add_scalar("train/epoch_loss", avg_loss, epoch)

        save_checkpoint(
            model, optimizer, epoch, {"loss": avg_loss},
            os.path.join(cfg.checkpoint_dir, "resume_checkpoint.pth"),
            scaler=scaler, global_step=global_step, best_dice=best_dice,
        )

        if epoch % 10 == 0 or epoch == cfg.epochs:
            print(f"\nValidation at epoch {epoch}:")
            val_scores = validate(model, val_dataset, cfg, device)
            mean_dice = val_scores["mean"]
            print(f"  → Mean Dice: {mean_dice:.4f}")
            writer.add_scalar("val/mean_dice", mean_dice, epoch)
            for key in ["CSF", "GM", "WM"]:
                if key in val_scores:
                    writer.add_scalar(f"val/dice_{key}", val_scores[key], epoch)
            if mean_dice > best_dice:
                best_dice = mean_dice
                save_checkpoint(
                    model, optimizer, epoch, val_scores,
                    os.path.join(cfg.checkpoint_dir, "best_model.pth"),
                    scaler=scaler, global_step=global_step, best_dice=best_dice,
                )
                print(f"  ★ New best (Dice={best_dice:.4f})")
            print()

        if time_limit_minutes and (time.time() - train_start_time) / 60.0 >= time_limit_minutes:
            print(f"\n⏱  Time limit after epoch {epoch}. Exiting.")
            writer.close()
            return

    save_checkpoint(
        model, optimizer, cfg.epochs, {"loss": avg_loss},
        os.path.join(cfg.checkpoint_dir, "final_model.pth"),
        scaler=scaler, global_step=global_step, best_dice=best_dice,
    )
    writer.close()
    print(f"\nTraining COMPLETE. Best Dice: {best_dice:.4f}")


if __name__ == "__main__":
    cfg = Config()
    train(cfg)