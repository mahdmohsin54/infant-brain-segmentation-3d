# iSeg-2019: 6-Month Infant Brain MRI Segmentation Pipeline

A complete training and inference pipeline for the [iSeg-2019 MICCAI Grand Challenge](https://iseg2019.web.unc.edu/) on multi-site infant brain MRI segmentation.

## Approach Summary

| Component | Choice | Rationale |
|---|---|---|
| Architecture | 3D Attention U-Net | Attention gates focus on ambiguous GM/WM boundaries |
| Normalization | Instance Norm | Site/scanner-invariant (no batch statistics) |
| Input | Dual-channel T1 + T2 | Complementary contrast for low-contrast 6-month tissue |
| Patch Sampling | Foreground-biased (70/30) | Addresses class imbalance (CSF << GM/WM) |
| Loss | Dice + Cross-Entropy | Handles class imbalance + voxel-level accuracy |
| Inference | Sliding window + Gaussian weighting + TTA | Smooth predictions, reduced boundary artifacts |
| Preprocessing | N4 bias correction, z-score normalization per volume | Multi-site intensity harmonization |

## Project Structure

```
iseg2019/
├── config.py          # All hyperparameters and paths
├── preprocessing.py   # N4 bias correction, normalization, brain mask
├── dataset.py         # PyTorch dataset with patch sampling + augmentation
├── model.py           # 3D Attention U-Net with deep supervision
├── losses.py          # Dice + CE combined loss
├── train.py           # Full training loop with validation + checkpointing
├── inference.py       # Sliding window inference + TTA on test subjects
├── utils.py           # Metrics, logging, helpers
├── run_preprocess.py  # Preprocess all data (run once)
├── run_train.py       # Entry point for training
├── run_inference.py   # Entry point for generating test predictions
└── README.md
```

## Setup

```bash
# 1. Create environment
conda create -n iseg python=3.10 -y
conda activate iseg

# 2. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install nibabel simpleitk numpy scipy scikit-image tqdm tensorboard

# 3. Organize data (download from https://iseg2019.web.unc.edu/)
# Expected structure:
# data/
#   iSeg-2019-Training/
#     subject-1-T1.hdr / .img
#     subject-1-T2.hdr / .img
#     subject-1-label.hdr / .img
#     subject-2-T1.hdr / .img
#     ...
#   iSeg-2019-Validation/    (if provided)
#     ...
#   iSeg-2019-Testing/
#     subject-14-T1.hdr / .img
#     subject-14-T2.hdr / .img
#     ...
```

## Usage

```bash
# Step 1: Preprocess (N4 bias correction + normalization) — run once
python run_preprocess.py --data_dir ./data

# Step 2: Train
python run_train.py --data_dir ./data/preprocessed --epochs 300 --gpus 0

# Step 3: Generate test predictions
python run_inference.py \
    --checkpoint ./checkpoints/best_model.pth \
    --test_dir ./data/preprocessed/iSeg-2019-Testing \
    --output_dir ./predictions

# Predictions will be saved as subject-{N}-label.nii.gz in the output directory.
# Upload these to the iSeg-2019 evaluation portal.
```

## Key Design Decisions

1. **Instance Normalization over Batch Norm**: Since iSeg-2019 tests multi-site
   generalization, InstanceNorm normalizes each volume independently — no reliance
   on training-set batch statistics that may not transfer across sites/scanners.

2. **Foreground-biased patch sampling**: 70% of patches are centered on foreground
   (GM/WM/CSF) voxels, 30% random. This ensures the network sees enough cortical
   boundary regions where GM/WM contrast is lowest.

3. **Test-time augmentation (TTA)**: Predictions are averaged over flipped versions
   of the input (original + 3 axis flips), improving robustness at boundaries.

4. **Deep supervision**: Auxiliary losses at intermediate decoder levels encourage
   good feature learning at multiple scales.

5. **Gaussian-weighted sliding window**: Overlapping patches with Gaussian weighting
   give higher confidence to patch centers, reducing tiling artifacts.
