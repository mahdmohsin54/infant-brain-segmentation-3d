"""
Utility functions:
- Dice score computation
- Sliding window inference with Gaussian weighting
- Test-time augmentation (TTA)
- Checkpoint management
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple
from scipy.ndimage import gaussian_filter


# ──────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────

def dice_score(pred: np.ndarray, target: np.ndarray, num_classes: int = 4) -> dict:
    """
    Compute per-class Dice score.
    Args:
        pred: (D, H, W) predicted labels
        target: (D, H, W) ground truth labels
    Returns:
        dict with keys 'CSF', 'GM', 'WM', 'mean'
    """
    class_names = {1: "CSF", 2: "GM", 3: "WM"}
    scores = {}

    for c in range(1, num_classes):
        p = (pred == c).astype(np.float32)
        g = (target == c).astype(np.float32)
        intersection = (p * g).sum()
        union = p.sum() + g.sum()
        if union == 0:
            scores[class_names[c]] = 1.0 if intersection == 0 else 0.0
        else:
            scores[class_names[c]] = (2.0 * intersection) / union

    scores["mean"] = np.mean([scores[class_names[c]] for c in range(1, num_classes)])
    return scores


def average_surface_distance(pred: np.ndarray, target: np.ndarray, spacing: Tuple[float, ...] = (1, 1, 1)):
    """Compute Average Surface Distance (ASD) for evaluation."""
    from scipy.ndimage import distance_transform_edt, binary_erosion

    pred_border = pred ^ binary_erosion(pred)
    target_border = target ^ binary_erosion(target)

    dt_pred = distance_transform_edt(~target_border, sampling=spacing)
    dt_target = distance_transform_edt(~pred_border, sampling=spacing)

    asd_pred = dt_pred[pred_border].mean() if pred_border.any() else 0.0
    asd_target = dt_target[target_border].mean() if target_border.any() else 0.0

    return (asd_pred + asd_target) / 2.0


# ──────────────────────────────────────────────────────────────────────
# Gaussian weighting for sliding window
# ──────────────────────────────────────────────────────────────────────

def get_gaussian_weight(patch_size: Tuple[int, int, int], sigma_scale: float = 0.125) -> np.ndarray:
    """Create a Gaussian importance map for a patch."""
    center = [(s - 1) / 2.0 for s in patch_size]
    sigmas = [s * sigma_scale for s in patch_size]

    weight = np.zeros(patch_size, dtype=np.float32)
    weight[tuple(s // 2 for s in patch_size)] = 1.0
    weight = gaussian_filter(weight, sigma=sigmas, mode="constant")
    weight = weight / weight.max()
    weight = np.clip(weight, 1e-6, None)
    return weight


# ──────────────────────────────────────────────────────────────────────
# Sliding Window Inference
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sliding_window_inference(
    model: torch.nn.Module,
    image: np.ndarray,  # (C, D, H, W) float32
    patch_size: Tuple[int, int, int] = (64, 64, 64),
    overlap: float = 0.5,
    device: torch.device = torch.device("cuda"),
    use_gaussian: bool = True,
    num_classes: int = 4,
) -> np.ndarray:
    """
    Run sliding window inference over a full volume.

    Args:
        model: trained segmentation model (eval mode)
        image: full volume, shape (C, D, H, W)
        patch_size: size of each inference patch
        overlap: fraction of overlap between adjacent patches
        device: torch device
        use_gaussian: weight predictions by Gaussian importance map
        num_classes: number of output classes

    Returns:
        Predicted label map, shape (D, H, W) as int64
    """
    C, D, H, W = image.shape
    pd, ph, pw = patch_size
    stride = tuple(max(int(p * (1 - overlap)), 1) for p in patch_size)
    sd, sh, sw = stride

    # Gaussian weight
    if use_gaussian:
        gauss_weight = get_gaussian_weight(patch_size)
        gauss_weight_tensor = torch.from_numpy(gauss_weight).to(device)
    else:
        gauss_weight_tensor = torch.ones(patch_size, device=device)

    # Accumulation buffers
    output_sum = torch.zeros((num_classes, D, H, W), device=device, dtype=torch.float32)
    weight_sum = torch.zeros((D, H, W), device=device, dtype=torch.float32)

    # Generate patch positions
    z_starts = list(range(0, max(D - pd, 0) + 1, sd))
    y_starts = list(range(0, max(H - ph, 0) + 1, sh))
    x_starts = list(range(0, max(W - pw, 0) + 1, sw))

    # Ensure last patch covers the boundary
    if len(z_starts) == 0 or z_starts[-1] + pd < D:
        z_starts.append(max(D - pd, 0))
    if len(y_starts) == 0 or y_starts[-1] + ph < H:
        y_starts.append(max(H - ph, 0))
    if len(x_starts) == 0 or x_starts[-1] + pw < W:
        x_starts.append(max(W - pw, 0))

    # Remove duplicates
    z_starts = sorted(set(z_starts))
    y_starts = sorted(set(y_starts))
    x_starts = sorted(set(x_starts))

    image_tensor = torch.from_numpy(image).to(device)

    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                # Extract patch
                patch = image_tensor[:, z0:z0+pd, y0:y0+ph, x0:x0+pw]

                # Pad if needed (for small volumes)
                actual_d, actual_h, actual_w = patch.shape[1:]
                if (actual_d, actual_h, actual_w) != patch_size:
                    padded = torch.zeros((C,) + patch_size, device=device)
                    padded[:, :actual_d, :actual_h, :actual_w] = patch
                    patch = padded

                # Forward pass
                logits = model(patch.unsqueeze(0))  # (1, C, pd, ph, pw)
                if isinstance(logits, (list, tuple)):
                    logits = logits[-1]  # use main output
                probs = F.softmax(logits[0], dim=0)  # (C, pd, ph, pw)

                # Weighted accumulation
                gw = gauss_weight_tensor[:actual_d, :actual_h, :actual_w]
                output_sum[:, z0:z0+actual_d, y0:y0+actual_h, x0:x0+actual_w] += (
                    probs[:, :actual_d, :actual_h, :actual_w] * gw.unsqueeze(0)
                )
                weight_sum[z0:z0+actual_d, y0:y0+actual_h, x0:x0+actual_w] += gw

    # Normalize
    weight_sum = torch.clamp(weight_sum, min=1e-8)
    output_sum /= weight_sum.unsqueeze(0)

    # Argmax
    pred = output_sum.argmax(dim=0).cpu().numpy().astype(np.int64)
    return pred


# ──────────────────────────────────────────────────────────────────────
# Test-Time Augmentation (TTA)
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_with_tta(
    model: torch.nn.Module,
    image: np.ndarray,  # (C, D, H, W)
    patch_size: Tuple[int, int, int] = (64, 64, 64),
    overlap: float = 0.5,
    device: torch.device = torch.device("cuda"),
    num_classes: int = 4,
) -> np.ndarray:
    """
    Inference with test-time augmentation (axis flips).
    Averages predictions over original + 3 axis flips.
    """
    C, D, H, W = image.shape

    # Collect softmax outputs for averaging
    all_probs = np.zeros((num_classes, D, H, W), dtype=np.float64)

    augmentations = [
        (False, False, False),  # original
        (True, False, False),   # flip D
        (False, True, False),   # flip H
        (False, False, True),   # flip W
    ]

    for flip_d, flip_h, flip_w in augmentations:
        aug_image = image.copy()

        if flip_d:
            aug_image = np.flip(aug_image, axis=1).copy()
        if flip_h:
            aug_image = np.flip(aug_image, axis=2).copy()
        if flip_w:
            aug_image = np.flip(aug_image, axis=3).copy()

        # Run sliding window inference to get label map
        # We need softmax probs, so we do it manually here
        pred_probs = _sliding_window_probs(
            model, aug_image, patch_size, overlap, device, num_classes
        )

        # Undo flips on the probability maps
        if flip_w:
            pred_probs = np.flip(pred_probs, axis=3).copy()
        if flip_h:
            pred_probs = np.flip(pred_probs, axis=2).copy()
        if flip_d:
            pred_probs = np.flip(pred_probs, axis=1).copy()

        all_probs += pred_probs

    all_probs /= len(augmentations)
    pred = all_probs.argmax(axis=0).astype(np.int64)
    return pred

@torch.no_grad()
def predict_with_tta_probs(
    model, image, patch_size=(64,64,64), overlap=0.5,
    device=torch.device("cuda"), num_classes=4,
) -> np.ndarray:
    """TTA that returns averaged probability maps instead of argmax."""
    C, D, H, W = image.shape
    all_probs = np.zeros((num_classes, D, H, W), dtype=np.float64)

    augmentations = [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ]

    for flip_d, flip_h, flip_w in augmentations:
        aug_image = image.copy()
        if flip_d:
            aug_image = np.flip(aug_image, axis=1).copy()
        if flip_h:
            aug_image = np.flip(aug_image, axis=2).copy()
        if flip_w:
            aug_image = np.flip(aug_image, axis=3).copy()

        pred_probs = _sliding_window_probs(
            model, aug_image, patch_size, overlap, device, num_classes
        )

        if flip_w:
            pred_probs = np.flip(pred_probs, axis=3).copy()
        if flip_h:
            pred_probs = np.flip(pred_probs, axis=2).copy()
        if flip_d:
            pred_probs = np.flip(pred_probs, axis=1).copy()

        all_probs += pred_probs

    all_probs /= len(augmentations)
    return all_probs

@torch.no_grad()
def _sliding_window_probs(
    model, image, patch_size, overlap, device, num_classes
) -> np.ndarray:
    """Sliding window inference returning softmax probabilities (not argmax)."""
    C, D, H, W = image.shape
    pd, ph, pw = patch_size
    stride = tuple(max(int(p * (1 - overlap)), 1) for p in patch_size)
    sd, sh, sw = stride

    gauss_weight = get_gaussian_weight(patch_size)
    gauss_weight_t = torch.from_numpy(gauss_weight).to(device)

    output_sum = torch.zeros((num_classes, D, H, W), device=device, dtype=torch.float32)
    weight_sum = torch.zeros((D, H, W), device=device, dtype=torch.float32)

    z_starts = sorted(set(list(range(0, max(D - pd, 0) + 1, sd)) + [max(D - pd, 0)]))
    y_starts = sorted(set(list(range(0, max(H - ph, 0) + 1, sh)) + [max(H - ph, 0)]))
    x_starts = sorted(set(list(range(0, max(W - pw, 0) + 1, sw)) + [max(W - pw, 0)]))

    image_t = torch.from_numpy(image).to(device)

    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                patch = image_t[:, z0:z0+pd, y0:y0+ph, x0:x0+pw]
                ad, ah, aw = patch.shape[1:]

                if (ad, ah, aw) != patch_size:
                    padded = torch.zeros((C,) + patch_size, device=device)
                    padded[:, :ad, :ah, :aw] = patch
                    patch = padded

                logits = model(patch.unsqueeze(0))
                if isinstance(logits, (list, tuple)):
                    logits = logits[-1]
                probs = F.softmax(logits[0], dim=0)

                gw = gauss_weight_t[:ad, :ah, :aw]
                output_sum[:, z0:z0+ad, y0:y0+ah, x0:x0+aw] += (
                    probs[:, :ad, :ah, :aw] * gw.unsqueeze(0)
                )
                weight_sum[z0:z0+ad, y0:y0+ah, x0:x0+aw] += gw

    weight_sum = torch.clamp(weight_sum, min=1e-8)
    output_sum /= weight_sum.unsqueeze(0)
    return output_sum.cpu().numpy()


# ──────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, metrics, path,
                    scaler=None, global_step=0, best_dice=0.0):
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "global_step": global_step,
        "best_dice": best_dice,
    }
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    torch.save(state, path)


def load_checkpoint(model, path, device="cuda", optimizer=None, scaler=None):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return (
        ckpt.get("epoch", 0),
        ckpt.get("metrics", {}),
        ckpt.get("global_step", 0),
        ckpt.get("best_dice", 0.0),
    )
