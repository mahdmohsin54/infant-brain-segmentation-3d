"""
Step 2: Train the 3D Attention U-Net.
Usage:
    python run_train.py --data_dir ./data/preprocessed --epochs 800 --gpus 0
    python run_train.py --data_dir ./data/preprocessed --resume ./checkpoints/resume_checkpoint.pth --time_limit 25
"""
import argparse
import os
import torch
from config import Config
from train import train


def main():
    parser = argparse.ArgumentParser(description="Train iSeg-2019 segmentation model")
    parser.add_argument("--data_dir", type=str, default="./data/preprocessed")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--base_filters", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--time_limit", type=float, default=None,
                        help="Auto-save and exit after this many minutes")
    parser.add_argument("--no_deep_supervision", action="store_true")
    parser.add_argument("--no_attention", action="store_true")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    cfg = Config()
    cfg.preprocessed_dir = args.data_dir
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.patch_size = (args.patch_size,) * 3
    cfg.infer_patch_size = (args.patch_size,) * 3
    cfg.base_filters = args.base_filters
    cfg.learning_rate = args.lr
    cfg.num_workers = args.num_workers
    cfg.seed = args.seed
    cfg.use_deep_supervision = not args.no_deep_supervision
    cfg.use_attention = not args.no_attention

    print("=" * 60)
    print("iSeg-2019 Training")
    print("=" * 60)
    print(f"  Data:          {cfg.preprocessed_dir}")
    print(f"  Epochs:        {cfg.epochs}")
    print(f"  Batch size:    {cfg.batch_size}")
    print(f"  Patch size:    {cfg.patch_size}")
    print(f"  Resume from:   {args.resume or 'scratch'}")
    print(f"  Time limit:    {args.time_limit or 'none'} min")
    print(f"  CUDA avail:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU:           {torch.cuda.get_device_name(0)}")
    print()

    train(cfg, resume_from=args.resume, time_limit_minutes=args.time_limit)


if __name__ == "__main__":
    main()