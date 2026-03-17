"""
Step 3: Generate predictions on test subjects for iSeg-2019 submission.

Usage:
    # Standard inference with TTA
    python run_inference.py \
        --checkpoint ./checkpoints/best_model.pth \
        --test_dir ./data/preprocessed/iSeg-2019-Testing \
        --output_dir ./predictions

    # Quick inference (no TTA, faster)
    python run_inference.py \
        --checkpoint ./checkpoints/best_model.pth \
        --test_dir ./data/preprocessed/iSeg-2019-Testing \
        --output_dir ./predictions \
        --no_tta

    # Validate on training subjects (with Dice scores)
    python run_inference.py \
        --checkpoint ./checkpoints/best_model.pth \
        --test_dir ./data/preprocessed \
        --output_dir ./val_predictions \
        --subjects 9 10 \
        --evaluate
"""
import argparse
import os
import torch

from config import Config
from inference import run_inference


def main():
    parser = argparse.ArgumentParser(description="iSeg-2019 test inference")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--test_dir", required=True,
                        help="Directory with preprocessed test volumes")
    parser.add_argument("--output_dir", default="./predictions",
                        help="Where to save predicted label maps")
    parser.add_argument("--patch_size", type=int, default=64,
                        help="Inference patch size (cubic)")
    parser.add_argument("--overlap", type=float, default=0.5,
                        help="Overlap ratio for sliding window (0.5 = 50%%)")
    parser.add_argument("--no_tta", action="store_true",
                        help="Disable test-time augmentation (faster)")
    parser.add_argument("--evaluate", action="store_true",
                        help="Compute Dice scores (requires ground truth labels)")
    parser.add_argument("--subjects", type=int, nargs="+", default=None,
                        help="Specific subject IDs (e.g., --subjects 11 12 13)")
    parser.add_argument("--gpus", type=str, default="0",
                        help="GPU ID to use")

    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    cfg = Config()
    cfg.infer_patch_size = (args.patch_size,) * 3
    cfg.infer_overlap = args.overlap
    cfg.use_tta = not args.no_tta

    print("=" * 60)
    print("iSeg-2019 Inference")
    print("=" * 60)
    print(f"  Checkpoint:    {args.checkpoint}")
    print(f"  Test dir:      {args.test_dir}")
    print(f"  Output dir:    {args.output_dir}")
    print(f"  Patch size:    {cfg.infer_patch_size}")
    print(f"  Overlap:       {cfg.infer_overlap}")
    print(f"  TTA:           {cfg.use_tta}")
    print(f"  Evaluate:      {args.evaluate}")
    print(f"  CUDA avail:    {torch.cuda.is_available()}")
    print()

    run_inference(
        checkpoint_path=args.checkpoint,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        cfg=cfg,
        subject_ids=args.subjects,
        evaluate=args.evaluate,
    )


if __name__ == "__main__":
    main()
