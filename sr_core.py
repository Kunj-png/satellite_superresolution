"""
sr_core.py - Core inference, data loading, preprocessing, and metric calculation
for Satellite Super-Resolution (Sentinel-2 10m to VENuS 5m).

Reuses the exact model architecture, weights, validation split, preprocessing,
and evaluation metrics defined in finalsatelite.ipynb.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from skimage.metrics import structural_similarity as ssim
import torch
import torch.nn as nn
import torch.nn.functional as F

# Default relative paths within the project directory
DEFAULT_CHECKPOINT = "best_sen2venus_SO2_10m_to_5m.pth"
DEFAULT_PAIRS_CSV = Path("SO2_training_pairs") / "pairs.csv"


class ResidualBlock(nn.Module):
    """Residual block matching Cell 7 in finalsatelite.ipynb."""
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + 0.1 * self.layers(x)


class ResidualSR(nn.Module):
    """ResidualSR model matching Cell 7 in finalsatelite.ipynb."""
    def __init__(self, bands=4, features=32, blocks=4):
        super().__init__()
        self.first = nn.Conv2d(bands, features, 3, padding=1)
        self.body = nn.Sequential(
            *[ResidualBlock(features) for _ in range(blocks)]
        )
        self.last = nn.Conv2d(features, bands, 3, padding=1)

    def forward(self, lr, output_size):
        baseline = F.interpolate(
            lr, size=output_size, mode="bicubic", align_corners=False
        )
        residual = self.last(self.body(self.first(baseline)))
        return torch.clamp(baseline + 0.1 * residual, 0, 1)


def get_device():
    """Detect CUDA GPU or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(checkpoint_path, device=None):
    """
    Loads the trained ResidualSR model checkpoint without modifying architecture or weights.
    """
    if device is None:
        device = get_device()

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    model = ResidualSR(bands=4, features=32, blocks=4).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, device


def resolve_file_path(project_dir, path_str, default_subfolder):
    """
    Resolves a file path from pairs.csv. If the path in pairs.csv is absolute
    and points to an old location, resolves it relative to project_dir.
    """
    project_dir = Path(project_dir)
    p = Path(path_str)
    if p.exists():
        return p

    # Try relative to project_dir / "SO2_training_pairs" / subfolder / filename
    candidate = project_dir / "SO2_training_pairs" / default_subfolder / p.name
    if candidate.exists():
        return candidate

    # Try relative to project_dir / subfolder / filename
    candidate2 = project_dir / default_subfolder / p.name
    if candidate2.exists():
        return candidate2

    return p


def load_validation_dataset(project_dir):
    """
    Recreates the exact validation split from finalsatelite.ipynb (Cell 6):
    - Reads pairs.csv
    - Extracts lr_date and hr_date
    - GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42) -> trainval vs test
    - GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42) -> train vs val
    Returns the exact 147 validation pairs as a DataFrame.
    """
    project_dir = Path(project_dir)
    manifest_path = project_dir / DEFAULT_PAIRS_CSV
    if not manifest_path.is_file():
        # Check direct path
        manifest_path = project_dir / "pairs.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Could not find pairs.csv. Checked {project_dir / DEFAULT_PAIRS_CSV} and {project_dir / 'pairs.csv'}"
            )

    pairs_df = pd.read_csv(manifest_path)

    # Extract acquisition dates exactly as notebook Cell 5/6
    if "lr_date" not in pairs_df.columns:
        pairs_df["lr_date"] = pairs_df["lr_source_in_index"].str.extract(r"SO2_(\d{4}-\d{2}-\d{2})")
    if "hr_date" not in pairs_df.columns:
        pairs_df["hr_date"] = pairs_df["hr_source_in_index"].str.extract(r"SO2_(\d{4}-\d{2}-\d{2})")

    # Split 1: 15% test
    split1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trainval_idx, _ = next(split1.split(pairs_df, groups=pairs_df["lr_date"]))
    trainval_df = pairs_df.iloc[trainval_idx].reset_index(drop=True)

    # Split 2: 17.65% validation of trainval (giving ~15% overall)
    split2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
    _, val_idx = next(split2.split(trainval_df, groups=trainval_df["lr_date"]))
    val_df = trainval_df.iloc[val_idx].reset_index(drop=True)

    # Resolve paths in case project directory was moved
    val_df["lr_resolved_path"] = val_df["lr_path"].apply(
        lambda p: str(resolve_file_path(project_dir, p, "LR_10m"))
    )
    val_df["hr_resolved_path"] = val_df["hr_path"].apply(
        lambda p: str(resolve_file_path(project_dir, p, "HR_5m"))
    )

    return val_df


def read_image(path):
    """
    Reads a 4-band TIFF (B2, B3, B4, B8) and performs standard reflectance scaling
    and clipping, exactly matching finalsatelite.ipynb Cells 7, 14, 16.
    Returns float32 numpy array with shape (4, H, W) in [0.0, 1.0].
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {path}")

    with rasterio.open(path) as src:
        image = src.read().astype(np.float32)

    # Convert reflectance stored with scale factor of 10,000 (standard Sentinel/VENuS)
    if np.nanmax(image) > 1.5:
        image /= 10000.0

    return np.clip(np.nan_to_num(image), 0.0, 1.0)


def to_display_rgb(image_chw, mode="RGB"):
    """
    Converts 4-band image (B2=0, B3=1, B4=2, B8=3) to display RGB (H, W, 3).
    Modes:
      - 'RGB': Natural Color: Red=B4 (idx 2), Green=B3 (idx 1), Blue=B2 (idx 0)
               Matches notebook Cells 5, 9, 14, 16: image[[2, 1, 0]].
      - 'FalseColor': Color Infrared: NIR=B8 (idx 3), Red=B4 (idx 2), Green=B3 (idx 1).
    """
    if mode == "FalseColor":
        # NIR, Red, Green
        bands = image_chw[[3, 2, 1]]
    else:
        # Red, Green, Blue (B4, B3, B2)
        bands = image_chw[[2, 1, 0]]
    return np.transpose(bands, (1, 2, 0))


def compute_contrast_limits(hr_rgb_hwc):
    """
    Computes shared contrast stretch limits using the 2nd and 98th percentiles
    of the HR reference image, matching Cells 9, 14, 16 of the notebook.
    """
    low, high = np.percentile(hr_rgb_hwc, [2, 98])
    if high <= low:
        high = low + 1e-4
    return float(low), float(high)


def apply_contrast_stretch(rgb_hwc, low, high):
    """
    Applies the shared 2-98% contrast stretch:
    clip((rgb - low) / (high - low), 0, 1).
    """
    stretched = (rgb_hwc - low) / max(high - low, 1e-8)
    return np.clip(stretched, 0.0, 1.0)


def run_model_inference(model, lr_np, target_shape, device):
    """
    Executes inference for a single LR image:
    - lr_np: (4, 128, 128) float32 numpy array
    - target_shape: (H, W) or (4, H, W) of the HR reference
    - returns: (sr_np, bicubic_np) as float32 numpy arrays with shape (4, H, W)
    """
    if len(target_shape) == 3:
        output_size = target_shape[1:]
    else:
        output_size = target_shape

    lr_t = torch.from_numpy(lr_np).unsqueeze(0).to(device)

    with torch.no_grad():
        sr_t = model(lr_t, output_size=output_size)
        bicubic_t = F.interpolate(
            lr_t,
            size=output_size,
            mode="bicubic",
            align_corners=False
        ).clamp(0, 1)

    sr_np = sr_t[0].cpu().numpy()
    bicubic_np = bicubic_t[0].cpu().numpy()
    return sr_np, bicubic_np


def calculate_metrics(sr_np, bicubic_np, hr_np):
    """
    Computes evaluation metrics matching finalsatelite.ipynb Cells 8 and 10:
    - sr_psnr: Peak Signal-to-Noise Ratio (dB)
    - bicubic_psnr: Bicubic baseline PSNR (dB)
    - gain_db: sr_psnr - bicubic_psnr (dB)
    - sr_rmse: Root Mean Square Error (reflectance scale [0, 1])
    - bicubic_rmse: Bicubic RMSE (reflectance scale [0, 1])
    - sr_ssim: Structural Similarity Index (mean across 4 bands)
    - bicubic_ssim: Bicubic Structural Similarity Index
    """
    sr_mse = float(np.mean((sr_np - hr_np) ** 2))
    bicubic_mse = float(np.mean((bicubic_np - hr_np) ** 2))

    sr_psnr = 10.0 * np.log10(1.0 / max(sr_mse, 1e-12))
    bicubic_psnr = 10.0 * np.log10(1.0 / max(bicubic_mse, 1e-12))
    gain_db = sr_psnr - bicubic_psnr

    sr_rmse = np.sqrt(sr_mse)
    bicubic_rmse = np.sqrt(bicubic_mse)

    # SSIM across each of the 4 bands (data range 1.0)
    sr_ssim_bands = [
        ssim(sr_np[c], hr_np[c], data_range=1.0) for c in range(sr_np.shape[0])
    ]
    bicubic_ssim_bands = [
        ssim(bicubic_np[c], hr_np[c], data_range=1.0) for c in range(bicubic_np.shape[0])
    ]

    return {
        "sr_psnr": sr_psnr,
        "bicubic_psnr": bicubic_psnr,
        "gain_db": gain_db,
        "sr_rmse": sr_rmse,
        "bicubic_rmse": bicubic_rmse,
        "sr_ssim": float(np.mean(sr_ssim_bands)),
        "bicubic_ssim": float(np.mean(bicubic_ssim_bands)),
    }


def save_sr_as_geotiff(output_path, sr_np, reference_hr_path):
    """
    Saves the 4-band SR prediction as a GeoTIFF, preserving the CRS and Affine transform
    from the reference HR GeoTIFF without altering data or model behavior.
    Values are scaled to standard reflectance int16 (x10000) or float32.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(reference_hr_path) as ref:
        profile = ref.profile.copy()

    # Configure profile for SR output
    profile.update({
        "height": sr_np.shape[1],
        "width": sr_np.shape[2],
        "count": sr_np.shape[0],
    })

    if profile["dtype"] in ("int16", "uint16"):
        data = np.clip(np.round(sr_np * 10000.0), -32768, 32767).astype(profile["dtype"])
    else:
        profile["dtype"] = "float32"
        data = sr_np.astype(np.float32)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(data)


def save_sr_as_png(output_path, display_rgb_hwc):
    """
    Saves the contrast-stretched display RGB image as standard PNG.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    uint8_img = np.clip(display_rgb_hwc * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(uint8_img).save(output_path)
