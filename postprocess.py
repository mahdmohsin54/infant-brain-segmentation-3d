"""
Topology-aware post-processing for iSeg-2019.

Key principles:
- Anatomical nesting: WM is inside GM, GM is inside the brain
- No holes in any tissue surface (critical for cortical thickness)
- Smooth, continuous surfaces
- Largest connected component per tissue
"""
import os
import sys
import glob
import numpy as np
import nibabel as nib
from scipy.ndimage import (
    binary_closing, binary_opening, binary_fill_holes,
    binary_dilation, binary_erosion,
    label as nd_label, gaussian_filter,
    generate_binary_structure,
)


def largest_connected_component(mask):
    """Keep only the largest connected component."""
    labeled, num_features = nd_label(mask)
    if num_features <= 1:
        return mask
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    return (labeled == largest).astype(mask.dtype)


def fill_holes_3d(mask):
    """Fill holes in all three orthogonal directions + 3D fill."""
    filled = binary_fill_holes(mask).astype(np.uint8)

    # Also fill slice-by-slice in each axis for stubborn holes
    for axis in range(3):
        for i in range(filled.shape[axis]):
            slc = [slice(None)] * 3
            slc[axis] = i
            slice_2d = filled[tuple(slc)]
            filled[tuple(slc)] = binary_fill_holes(slice_2d).astype(np.uint8)

    return filled


def smooth_binary_mask(mask, sigma=0.8, threshold=0.5):
    """Smooth a binary mask using Gaussian blur + re-threshold."""
    smoothed = gaussian_filter(mask.astype(np.float32), sigma=sigma)
    return (smoothed > threshold).astype(np.uint8)


def postprocess_from_probs(probs, sigma=1.0):
    """
    Full topology-aware post-processing from soft probability maps.

    Args:
        probs: (num_classes, D, H, W) probability maps
        sigma: Gaussian smoothing sigma for probabilities

    Returns:
        (D, H, W) int label map with correct topology
    """
    num_classes = probs.shape[0]
    D, H, W = probs.shape[1:]

    # Step 1: Smooth probabilities before argmax
    # This is the single most impactful step for surface quality
    smoothed_probs = np.zeros_like(probs)
    for c in range(num_classes):
        smoothed_probs[c] = gaussian_filter(probs[c], sigma=sigma)

    # Step 2: Initial argmax
    pred = smoothed_probs.argmax(axis=0).astype(np.uint8)

    # Step 3: Build brain mask from all non-background tissue
    brain_mask = (pred > 0).astype(np.uint8)
    brain_mask = largest_connected_component(brain_mask)
    brain_mask = fill_holes_3d(brain_mask)
    brain_mask = binary_closing(brain_mask, iterations=3).astype(np.uint8)
    brain_mask = fill_holes_3d(brain_mask)

    # Zero out everything outside brain
    pred[brain_mask == 0] = 0

    # Step 4: Build tissue masks with anatomical nesting
    # Strategy: Build from inside out
    # WM (innermost) -> GM (wraps WM) -> CSF (wraps GM)

    # --- White Matter (Label 3) ---
    wm = (pred == 3).astype(np.uint8)
    wm = largest_connected_component(wm)
    wm = fill_holes_3d(wm)
    wm = binary_closing(wm, iterations=2).astype(np.uint8)
    wm = fill_holes_3d(wm)
    wm = smooth_binary_mask(wm, sigma=0.8, threshold=0.5)
    # WM must be inside brain
    wm = wm * brain_mask

    # --- Gray Matter (Label 2) ---
    # GM should wrap around WM with no gaps
    gm = (pred == 2).astype(np.uint8)
    # Include WM region and dilate to ensure GM wraps WM
    gm_plus_wm = np.logical_or(gm, wm).astype(np.uint8)
    gm_plus_wm = largest_connected_component(gm_plus_wm)
    gm_plus_wm = fill_holes_3d(gm_plus_wm)
    gm_plus_wm = binary_closing(gm_plus_wm, iterations=2).astype(np.uint8)
    gm_plus_wm = fill_holes_3d(gm_plus_wm)
    gm_plus_wm = smooth_binary_mask(gm_plus_wm, sigma=0.8, threshold=0.5)
    gm_plus_wm = gm_plus_wm * brain_mask
    # GM is the region that's in (GM+WM) but not WM
    gm = (gm_plus_wm > 0) & (wm == 0)
    gm = gm.astype(np.uint8)

    # --- CSF (Label 1) ---
    # CSF is everything in brain that's not GM or WM
    csf = brain_mask.copy()
    csf[wm > 0] = 0
    csf[gm > 0] = 0

    # Step 5: Assemble final label map with strict nesting
    # Priority: WM > GM > CSF (innermost wins)
    final = np.zeros((D, H, W), dtype=np.uint8)
    final[csf > 0] = 1   # CSF
    final[gm > 0] = 2    # GM overwrites CSF
    final[wm > 0] = 3    # WM overwrites GM

    # Step 6: Final cleanup — remove any tiny isolated components
    for c in [1, 2, 3]:
        class_mask = (final == c).astype(np.uint8)
        labeled, num = nd_label(class_mask)
        if num > 1:
            sizes = np.bincount(labeled.ravel())
            sizes[0] = 0
            # Remove components smaller than 100 voxels
            for comp_id in range(1, num + 1):
                if sizes[comp_id] < 100:
                    final[labeled == comp_id] = 0

    # Step 7: Fill any remaining unlabeled voxels inside brain
    unlabeled_in_brain = (brain_mask > 0) & (final == 0)
    if unlabeled_in_brain.any():
        # Assign to nearest class using dilated neighbors
        temp = final.copy()
        for _ in range(10):
            for c in [2, 1, 3]:  # prefer GM for unlabeled voxels
                dilated = binary_dilation((temp == c), iterations=1)
                fill_mask = unlabeled_in_brain & dilated & (temp == 0)
                temp[fill_mask] = c
                unlabeled_in_brain = (brain_mask > 0) & (temp == 0)
            if not unlabeled_in_brain.any():
                break
        final = temp

    return final


def postprocess_from_labels(label_arr, num_classes=4):
    """
    Post-process from hard labels (no probability maps available).
    Less ideal but still applies topology corrections.
    """
    D, H, W = label_arr.shape

    # Create pseudo-probabilities from labels
    probs = np.zeros((num_classes, D, H, W), dtype=np.float32)
    for c in range(num_classes):
        probs[c] = (label_arr == c).astype(np.float32)

    return postprocess_from_probs(probs, sigma=1.2)


def postprocess_all(input_dir, output_dir, probs_dir=None):
    os.makedirs(output_dir, exist_ok=True)

    label_files = sorted(glob.glob(os.path.join(input_dir, "*-label.nii.gz")))
    if not label_files:
        print(f"No label files found in {input_dir}")
        return

    for fpath in label_files:
        fname = os.path.basename(fpath)
        subject_name = fname.replace("-label.nii.gz", "")
        print(f"\nPost-processing {fname}...")

        nii = nib.load(fpath)
        label = nii.get_fdata().astype(np.int64)

        # Try to load probability maps for better results
        prob_path = None
        if probs_dir:
            prob_path = os.path.join(probs_dir, f"{subject_name}-probs.npy")

        if prob_path and os.path.exists(prob_path):
            print(f"  Using probability maps: {prob_path}")
            probs = np.load(prob_path)
            cleaned = postprocess_from_probs(probs, sigma=1.0)
        else:
            print(f"  No probability maps found, using hard labels")
            cleaned = postprocess_from_labels(label)

        # Save
        out_nii = nib.Nifti1Image(cleaned.astype(np.float32), nii.affine, nii.header)
        out_nii.header.set_data_dtype(np.uint8)
        out_path = os.path.join(output_dir, fname)
        nib.save(out_nii, out_path)
        print(f"  Saved: {out_path}")

        # Print stats
        for c, name in [(1, "CSF"), (2, "GM"), (3, "WM")]:
            before = (label == c).sum()
            after = (cleaned == c).sum()
            print(f"  {name}: {before:,} → {after:,} voxels")

        # Topology checks
        for c, name in [(3, "WM"), (2, "GM")]:
            mask = (cleaned == c).astype(np.uint8)
            _, num_components = nd_label(mask)
            has_holes = not np.array_equal(
                binary_fill_holes(mask).astype(np.uint8), mask
            )
            print(f"  {name}: {num_components} component(s), "
                  f"holes={'YES ⚠' if has_holes else 'NO ✓'}")

    print(f"\nDone. Cleaned predictions in: {output_dir}")


if __name__ == "__main__":
    input_dir = sys.argv[1] if len(sys.argv) > 1 else "./predictions"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./predictions_cleaned"
    probs_dir = sys.argv[3] if len(sys.argv) > 3 else None

    # Auto-detect probs directory
    if probs_dir is None:
        default_probs = os.path.join(input_dir, "probabilities")
        if os.path.exists(default_probs):
            probs_dir = default_probs

    postprocess_all(input_dir, output_dir, probs_dir)