"""
Inference pipeline for iSeg-2019 test subjects.
Saves both hard labels and soft probability maps.
"""
import os
import time
import numpy as np
import nibabel as nib
import torch
from tqdm import tqdm

from config import Config
from dataset import ISeg2019InferenceDataset
from model import AttentionUNet3D
from utils import (
    sliding_window_inference,
    predict_with_tta,
    predict_with_tta_probs,
    load_checkpoint,
    dice_score,
)


def run_inference(
    checkpoint_path: str,
    test_dir: str,
    output_dir: str,
    cfg: Config = None,
    subject_ids: list = None,
    evaluate: bool = False,
):
    if cfg is None:
        cfg = Config()

    os.makedirs(output_dir, exist_ok=True)
    probs_dir = os.path.join(output_dir, "probabilities")
    os.makedirs(probs_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading model from {checkpoint_path}")
    model = AttentionUNet3D(
        in_channels=cfg.in_channels,
        num_classes=cfg.num_classes,
        base_filters=cfg.base_filters,
        use_attention=cfg.use_attention,
        use_deep_supervision=cfg.use_deep_supervision,
        dropout=0.0,
    ).to(device)

    epoch, metrics, _, _ = load_checkpoint(model, checkpoint_path, device)
    model.eval()
    print(f"Model loaded (trained for {epoch} epochs, metrics: {metrics})")

    test_dataset = ISeg2019InferenceDataset(
        data_dir=test_dir,
        subject_ids=subject_ids,
    )

    if len(test_dataset) == 0:
        print("No test subjects found.")
        return

    all_scores = []
    print(f"\nRunning inference on {len(test_dataset)} subjects...")
    print(f"  Patch size: {cfg.infer_patch_size}")
    print(f"  Overlap: {cfg.infer_overlap}")
    print(f"  TTA: {cfg.use_tta}")
    print()

    for i in range(len(test_dataset)):
        subject = test_dataset[i]
        name = subject["name"]
        image = subject["image"]

        print(f"Processing {name} (shape: {image.shape[1:]})...")
        t0 = time.time()

        if cfg.use_tta:
            probs = predict_with_tta_probs(
                model=model, image=image,
                patch_size=cfg.infer_patch_size,
                overlap=cfg.infer_overlap,
                device=device, num_classes=cfg.num_classes,
            )
        else:
            from utils import _sliding_window_probs
            probs = _sliding_window_probs(
                model, image, cfg.infer_patch_size,
                cfg.infer_overlap, device, cfg.num_classes,
            )

        # Save raw probabilities for post-processing
        prob_path = os.path.join(probs_dir, f"{name}-probs.npy")
        np.save(prob_path, probs.astype(np.float32))
        print(f"  Saved probabilities: {prob_path}")

        # Argmax for basic prediction
        pred = probs.argmax(axis=0).astype(np.uint8)

        elapsed = time.time() - t0
        print(f"  Inference time: {elapsed:.1f}s")
        print(f"  Predicted labels: {np.unique(pred)}")

        pred_nii = nib.Nifti1Image(
            pred.astype(np.float32),
            affine=subject["affine"],
            header=subject["header"],
        )
        pred_nii.header.set_data_dtype(np.uint8)

        out_path = os.path.join(output_dir, f"{name}-label.nii.gz")
        nib.save(pred_nii, out_path)
        print(f"  Saved: {out_path}")

        if evaluate and subject["label"] is not None:
            scores = dice_score(pred, subject["label"], cfg.num_classes)
            all_scores.append(scores)
            print(f"  Dice: CSF={scores['CSF']:.4f}  GM={scores['GM']:.4f}  "
                  f"WM={scores['WM']:.4f}  Mean={scores['mean']:.4f}")
        print()

    print("=" * 60)
    print(f"Predictions saved to: {output_dir}")
    print(f"Probabilities saved to: {probs_dir}")

    if all_scores:
        avg = {key: np.mean([s[key] for s in all_scores]) for key in all_scores[0]}
        print(f"\nAverage Dice: CSF={avg.get('CSF',0):.4f}  GM={avg.get('GM',0):.4f}  "
              f"WM={avg.get('WM',0):.4f}  Mean={avg.get('mean',0):.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="iSeg-2019 inference")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_dir", required=True)
    parser.add_argument("--output_dir", default="./predictions")
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    args = parser.parse_args()

    cfg = Config()
    cfg.infer_patch_size = (args.patch_size,) * 3
    cfg.infer_overlap = args.overlap
    cfg.use_tta = not args.no_tta

    run_inference(
        checkpoint_path=args.checkpoint,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        cfg=cfg,
        subject_ids=args.subjects,
        evaluate=args.evaluate,
    )