"""
PyTorch Dataset for iSeg-2019.
- Loads preprocessed NIfTI volumes (T1 + T2 + label)
- Foreground-biased random patch sampling
- On-the-fly data augmentation (flips, intensity, noise)
"""
import os
import glob
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
from typing import List, Tuple, Optional
from scipy.ndimage import rotate as ndimage_rotate, zoom as ndimage_zoom


class ISeg2019Dataset(Dataset):
    """
    Training dataset: random patch extraction from full volumes.
    Each __getitem__ returns one random patch from a random volume.
    """

    def __init__(
        self,
        data_dir: str,
        subject_ids: List[int],
        patch_size: Tuple[int, int, int] = (64, 64, 64),
        num_patches_per_volume: int = 16,
        foreground_ratio: float = 0.7,
        augment: bool = True,
        aug_config: dict = None,
    ):
        self.patch_size = patch_size
        self.num_patches_per_volume = num_patches_per_volume
        self.foreground_ratio = foreground_ratio
        self.augment = augment
        self.aug_config = aug_config or {}

        # Load all volumes into memory for fast patch extraction
        self.volumes = []
        for sid in subject_ids:
            subject_name = f"subject-{sid}"
            t1_path = self._find_file(data_dir, f"{subject_name}-T1")
            t2_path = self._find_file(data_dir, f"{subject_name}-T2")
            label_path = self._find_file(data_dir, f"{subject_name}-label")

            if t1_path is None or t2_path is None:
                print(f"Warning: Missing T1/T2 for {subject_name} in {data_dir}, skipping.")
                continue

            t1 = nib.load(t1_path).get_fdata().astype(np.float32)
            t2 = nib.load(t2_path).get_fdata().astype(np.float32)

            if label_path is not None:
                label = nib.load(label_path).get_fdata().astype(np.int64)
            else:
                label = np.zeros_like(t1, dtype=np.int64)

            # Stack T1+T2 as 2-channel input: (2, D, H, W)
            image = np.stack([t1, t2], axis=0)

            # Precompute foreground voxel coordinates for biased sampling
            fg_coords = np.argwhere(label > 0)  # (N, 3)

            self.volumes.append({
                "image": image,
                "label": label,
                "fg_coords": fg_coords,
                "name": subject_name,
            })

        if len(self.volumes) == 0:
            raise RuntimeError(f"No subjects loaded from {data_dir} with IDs {subject_ids}")
        print(f"Loaded {len(self.volumes)} training volumes.")

    def _find_file(self, data_dir: str, prefix: str) -> Optional[str]:
        """Find a NIfTI file matching the prefix in data_dir (recursive)."""
        for ext in [".nii.gz", ".nii"]:
            candidates = glob.glob(os.path.join(data_dir, "**", f"{prefix}{ext}"), recursive=True)
            if candidates:
                return candidates[0]
        return None

    def __len__(self):
        return len(self.volumes) * self.num_patches_per_volume

    def __getitem__(self, idx):
        vol_idx = idx % len(self.volumes)
        vol = self.volumes[vol_idx]

        image = vol["image"]  # (2, D, H, W)
        label = vol["label"]  # (D, H, W)
        fg_coords = vol["fg_coords"]

        # Extract a random patch (foreground-biased)
        patch_img, patch_lbl = self._extract_patch(image, label, fg_coords)

        # Augmentation
        if self.augment:
            patch_img, patch_lbl = self._augment(patch_img, patch_lbl)

        return (
            torch.from_numpy(patch_img.copy()),
            torch.from_numpy(patch_lbl.copy()).long(),
        )

    def _extract_patch(self, image, label, fg_coords):
        """Extract a patch, biased toward foreground voxels."""
        D, H, W = label.shape
        pd, ph, pw = self.patch_size

        # Decide if this patch is foreground-centered
        use_fg = (np.random.rand() < self.foreground_ratio) and (len(fg_coords) > 0)

        if use_fg:
            # Pick a random foreground voxel as center
            idx = np.random.randint(len(fg_coords))
            cz, cy, cx = fg_coords[idx]
        else:
            # Random center
            cz = np.random.randint(0, D)
            cy = np.random.randint(0, H)
            cx = np.random.randint(0, W)

        # Compute start coordinates, clamped to volume bounds
        z0 = min(max(cz - pd // 2, 0), max(D - pd, 0))
        y0 = min(max(cy - ph // 2, 0), max(H - ph, 0))
        x0 = min(max(cx - pw // 2, 0), max(W - pw, 0))

        patch_img = image[:, z0:z0+pd, y0:y0+ph, x0:x0+pw]
        patch_lbl = label[z0:z0+pd, y0:y0+ph, x0:x0+pw]

        # Pad if volume is smaller than patch size
        if patch_img.shape[1:] != (pd, ph, pw):
            padded_img = np.zeros((2, pd, ph, pw), dtype=np.float32)
            padded_lbl = np.zeros((pd, ph, pw), dtype=np.int64)
            sd, sh, sw = patch_img.shape[1:]
            padded_img[:, :sd, :sh, :sw] = patch_img
            padded_lbl[:sd, :sh, :sw] = patch_lbl
            patch_img, patch_lbl = padded_img, padded_lbl

        return patch_img, patch_lbl

    def _augment(self, image, label):
        """On-the-fly data augmentation."""
        cfg = self.aug_config

        # Random flips along each axis
        for axis in [1, 2, 3]:  # D, H, W for image (axis 0 is channel)
            if np.random.rand() < cfg.get("flip_prob", 0.5):
                image = np.flip(image, axis=axis)
                label = np.flip(label, axis=axis - 1)  # label has no channel dim

        # Intensity augmentation (per-channel)
        if np.random.rand() < 0.5:
            shift_range = cfg.get("intensity_shift", 0.1)
            scale_range = cfg.get("intensity_scale", 0.1)
            for c in range(image.shape[0]):
                shift = np.random.uniform(-shift_range, shift_range)
                scale = np.random.uniform(1 - scale_range, 1 + scale_range)
                image[c] = image[c] * scale + shift

        # Gaussian noise
        if np.random.rand() < 0.3:
            noise_std = cfg.get("gaussian_noise_std", 0.01)
            noise = np.random.normal(0, noise_std, image.shape).astype(np.float32)
            image = image + noise

        return image, label


class ISeg2019InferenceDataset(Dataset):
    """
    Inference dataset: returns full volumes (no patching).
    Used with sliding window inference.
    """

    def __init__(self, data_dir: str, subject_ids: List[int] = None):
        self.subjects = []

        # Auto-detect subjects if IDs not specified
        if subject_ids is not None:
            names = [f"subject-{sid}" for sid in subject_ids]
        else:
            # Find all T1 files
            t1_files = sorted(
                glob.glob(os.path.join(data_dir, "**", "*-T1.nii.gz"), recursive=True)
            )
            names = [
                os.path.basename(f).replace("-T1.nii.gz", "") for f in t1_files
            ]

        for name in names:
            t1_path = self._find(data_dir, f"{name}-T1")
            t2_path = self._find(data_dir, f"{name}-T2")
            if t1_path is None or t2_path is None:
                print(f"Warning: skipping {name}, missing T1 or T2.")
                continue

            t1_nii = nib.load(t1_path)
            t2_nii = nib.load(t2_path)

            t1 = t1_nii.get_fdata().astype(np.float32)
            t2 = t2_nii.get_fdata().astype(np.float32)
            image = np.stack([t1, t2], axis=0)  # (2, D, H, W)

            # Load label if available (for validation)
            label_path = self._find(data_dir, f"{name}-label")
            if label_path is not None:
                label = nib.load(label_path).get_fdata().astype(np.int64)
            else:
                label = None

            self.subjects.append({
                "image": image,
                "label": label,
                "name": name,
                "affine": t1_nii.affine,
                "header": t1_nii.header,
            })

        print(f"Loaded {len(self.subjects)} inference subjects.")

    def _find(self, data_dir, prefix):
        for ext in [".nii.gz", ".nii"]:
            paths = glob.glob(os.path.join(data_dir, "**", f"{prefix}{ext}"), recursive=True)
            if paths:
                return paths[0]
        return None

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, idx):
        return self.subjects[idx]
