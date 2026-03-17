"""
Preprocessing pipeline for iSeg-2019.
- N4 bias field correction (via SimpleITK)
- Z-score intensity normalization within brain mask
- Save as NIfTI (.nii.gz) for downstream use
"""
import os
import glob
import numpy as np
import SimpleITK as sitk
from pathlib import Path


def compute_brain_mask(t1_arr: np.ndarray, t2_arr: np.ndarray) -> np.ndarray:
    """Simple brain mask from combined T1+T2 (Otsu thresholding)."""
    combined = t1_arr.astype(np.float64) + t2_arr.astype(np.float64)
    sitk_img = sitk.GetImageFromArray(combined)
    otsu = sitk.OtsuThresholdImageFilter()
    otsu.SetInsideValue(0)
    otsu.SetOutsideValue(1)
    mask_sitk = otsu.Execute(sitk_img)
    mask = sitk.GetArrayFromImage(mask_sitk).astype(np.uint8)
    return mask


def n4_bias_correction(image_sitk: sitk.Image, mask_sitk: sitk.Image = None) -> sitk.Image:
    """Apply N4 bias field correction."""
    image_float = sitk.Cast(image_sitk, sitk.sitkFloat32)

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30, 20])
    corrector.SetConvergenceThreshold(1e-6)

    if mask_sitk is not None:
        corrected = corrector.Execute(image_float, mask_sitk)
    else:
        corrected = corrector.Execute(image_float)
    return corrected


def zscore_normalize(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Z-score normalization within the brain mask."""
    brain_voxels = arr[mask > 0]
    if len(brain_voxels) == 0:
        return arr.astype(np.float32)
    mean = brain_voxels.mean()
    std = brain_voxels.std()
    if std < 1e-8:
        std = 1.0
    normalized = (arr - mean) / std
    # Zero out background
    normalized[mask == 0] = 0
    return normalized.astype(np.float32)


def load_analyze_as_sitk(hdr_path: str) -> sitk.Image:
    """Load Analyze (.hdr/.img) or NIfTI files via SimpleITK."""
    return sitk.ReadImage(hdr_path)


def preprocess_subject(
    t1_path: str,
    t2_path: str,
    label_path: str,
    output_dir: str,
    subject_name: str,
    do_n4: bool = True,
):
    """Full preprocessing for one subject."""
    os.makedirs(output_dir, exist_ok=True)

    print(f"  Loading {subject_name}...")
    t1_sitk = load_analyze_as_sitk(t1_path)
    t2_sitk = load_analyze_as_sitk(t2_path)

    t1_arr = sitk.GetArrayFromImage(t1_sitk).astype(np.float64)
    t2_arr = sitk.GetArrayFromImage(t2_sitk).astype(np.float64)

    # Brain mask
    mask = compute_brain_mask(t1_arr, t2_arr)
    mask_sitk = sitk.GetImageFromArray(mask.astype(np.uint8))
    mask_sitk.CopyInformation(t1_sitk)

    # N4 bias correction
    if do_n4:
        print(f"  N4 correction for {subject_name} T1...")
        t1_sitk = n4_bias_correction(t1_sitk, mask_sitk)
        t1_arr = sitk.GetArrayFromImage(t1_sitk).astype(np.float64)

        print(f"  N4 correction for {subject_name} T2...")
        t2_sitk = n4_bias_correction(t2_sitk, mask_sitk)
        t2_arr = sitk.GetArrayFromImage(t2_sitk).astype(np.float64)

    # Z-score normalize
    t1_norm = zscore_normalize(t1_arr, mask)
    t2_norm = zscore_normalize(t2_arr, mask)

    # Save preprocessed volumes
    def save_nifti(arr, reference_sitk, filename):
        img = sitk.GetImageFromArray(arr)
        img.CopyInformation(reference_sitk)
        sitk.WriteImage(img, os.path.join(output_dir, filename))

    save_nifti(t1_norm, t1_sitk, f"{subject_name}-T1.nii.gz")
    save_nifti(t2_norm, t2_sitk, f"{subject_name}-T2.nii.gz")
    save_nifti(mask.astype(np.float32), t1_sitk, f"{subject_name}-mask.nii.gz")

    # Save label if exists
    if label_path and os.path.exists(label_path):
        label_sitk = load_analyze_as_sitk(label_path)
        label_arr = sitk.GetArrayFromImage(label_sitk).astype(np.uint8)
        save_nifti(label_arr.astype(np.float32), label_sitk, f"{subject_name}-label.nii.gz")

    print(f"  ✓ {subject_name} done → {output_dir}")


def find_subjects(data_dir: str):
    """
    Auto-detect subjects in a directory.
    Handles both .hdr/.img (Analyze) and .nii/.nii.gz (NIfTI) formats.
    Returns list of (subject_name, t1_path, t2_path, label_path_or_None).
    """
    subjects = []
    # Try Analyze format first
    t1_files = sorted(glob.glob(os.path.join(data_dir, "*-T1.hdr")))
    if not t1_files:
        t1_files = sorted(glob.glob(os.path.join(data_dir, "*-T1.nii.gz")))
    if not t1_files:
        t1_files = sorted(glob.glob(os.path.join(data_dir, "*-T1.nii")))

    for t1_path in t1_files:
        basename = os.path.basename(t1_path)
        # Extract subject name: "subject-1-T1.hdr" -> "subject-1"
        ext = ".hdr" if basename.endswith(".hdr") else ".nii.gz" if basename.endswith(".nii.gz") else ".nii"
        subject_name = basename.replace(f"-T1{ext}", "")

        t2_path = t1_path.replace("-T1", "-T2")
        label_path = t1_path.replace("-T1", "-label")

        if not os.path.exists(t2_path):
            print(f"  Warning: T2 not found for {subject_name}, skipping.")
            continue

        label_path = label_path if os.path.exists(label_path) else None
        subjects.append((subject_name, t1_path, t2_path, label_path))

    return subjects


def preprocess_all(data_dir: str, output_base: str, do_n4: bool = True):
    """Preprocess all subjects found in subdirectories of data_dir."""
    print(f"Scanning {data_dir} for subjects...")

    # Check top-level and subdirectories
    subdirs = [data_dir] + sorted(glob.glob(os.path.join(data_dir, "*")))

    total = 0
    for d in subdirs:
        if not os.path.isdir(d):
            continue
        subjects = find_subjects(d)
        if not subjects:
            continue

        rel = os.path.relpath(d, data_dir)
        out_dir = os.path.join(output_base, rel) if rel != "." else output_base

        print(f"\nProcessing {len(subjects)} subjects in {d} → {out_dir}")
        for subject_name, t1, t2, label in subjects:
            preprocess_subject(t1, t2, label, out_dir, subject_name, do_n4=do_n4)
            total += 1

    print(f"\n{'='*50}")
    print(f"Preprocessing complete. {total} subjects processed.")
    print(f"Output: {output_base}")
