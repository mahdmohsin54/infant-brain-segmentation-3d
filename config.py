"""
iSeg-2019 Configuration
All hyperparameters and paths in one place.
"""
import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Config:
    # ── Paths ──────────────────────────────────────────────────────────
    data_dir: str = "./data"
    preprocessed_dir: str = "./data/preprocessed"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    prediction_dir: str = "./predictions"

    # ── Data ───────────────────────────────────────────────────────────
    # iSeg-2019 Training: subjects 1-10, Testing: subjects 11-23 (varies)
    train_subject_ids: List[int] = field(default_factory=lambda: list(range(1, 11)))
    # Hold out last 2 training subjects for validation
    val_subject_ids: List[int] = field(default_factory=lambda: [9, 10])
    train_only_subject_ids: List[int] = field(default_factory=lambda: list(range(1, 9)))

    num_classes: int = 4  # 0=background, 1=CSF, 2=GM, 3=WM
    in_channels: int = 2  # T1 + T2

    # ── Preprocessing ──────────────────────────────────────────────────
    do_n4_bias_correction: bool = True
    target_spacing: Tuple[float, float, float] = None  # None = keep original spacing

    # ── Patch / Augmentation ───────────────────────────────────────────
    patch_size: Tuple[int, int, int] = (64, 64, 64)
    foreground_ratio: float = 0.7  # fraction of patches centered on foreground
    num_patches_per_volume: int = 16  # patches sampled per volume per epoch

    # Augmentation
    aug_flip_prob: float = 0.5
    aug_rotate_prob: float = 0.3
    aug_rotate_range: float = 15.0  # degrees
    aug_scale_range: Tuple[float, float] = (0.85, 1.15)
    aug_intensity_shift: float = 0.1
    aug_intensity_scale: float = 0.1
    aug_gaussian_noise_std: float = 0.01
    aug_elastic_prob: float = 0.2

    # ── Model ──────────────────────────────────────────────────────────
    base_filters: int = 32
    # Encoder channel progression: 32 -> 64 -> 128 -> 256 -> 512
    encoder_channels: Tuple[int, ...] = (32, 64, 128, 256)
    bottleneck_channels: int = 512
    use_attention: bool = True
    use_deep_supervision: bool = True
    dropout_rate: float = 0.1

    # ── Training ───────────────────────────────────────────────────────
    epochs: int = 300
    batch_size: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    scheduler: str = "cosine"  # "cosine" or "plateau"
    warmup_epochs: int = 10
    dice_weight: float = 1.0
    ce_weight: float = 1.0

    # Deep supervision loss weights (from coarsest to finest aux output)
    ds_weights: Tuple[float, ...] = (0.1, 0.2, 0.4, 1.0)

    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42

    # ── Inference ──────────────────────────────────────────────────────
    # Sliding window
    infer_patch_size: Tuple[int, int, int] = (64, 64, 64)
    infer_overlap: float = 0.5  # 50% overlap between patches
    use_gaussian_weighting: bool = True

    # Test-time augmentation: average over flips
    use_tta: bool = True

    def __post_init__(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.prediction_dir, exist_ok=True)
