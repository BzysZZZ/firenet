import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

try:
    from seg_dataset import (
        TorchvisionNormalize10Bands,
        build_segmentation_samples,
        load_binary_mask,
        read_multispectral_image,
    )
except ImportError:
    from voc12.datasetloader import (
        TorchvisionNormalize10Bands,
        build_segmentation_samples,
        load_binary_mask,
        read_multispectral_image,
    )

from unet import UNet

DEFAULT_ABLATION_RUNS = [
    ("cls_only", Path(r"E:\DWSLNet-main\voc12\checkpoints_unet_ablation\cls_only\cls_only_bestiou_0.8047_0121_best_unet.pth")),
    ("full", Path(r"E:\DWSLNet-main\voc12\checkpoints_unet_ablation\full\full_bestiou_0.5822_0122_best_unet.pth")),
    ("cam_only", Path(r"E:\DWSLNet-main\voc12\checkpoints_unet_ablation\cam_only\cam_only_bestiou_0.6633_0124_best_unet.pth")),
    ("no_mean_cam", Path(r"E:\DWSLNet-main\voc12\checkpoints_unet_ablation\no_mean_cam\no_mean_cam_bestiou_0.4040_0125_best_unet.pth")),
    ("no_phy", Path(r"E:\DWSLNet-main\voc12\checkpoints_unet_ablation\no_phy\no_phy_bestiou_0.6562_0127_best_unet.pth")),
    ("swir_nbr", Path(r"E:\DWSLNet-main\voc12\checkpoints_unet_ablation\swir_nbr\swir_nbr_bestiou_0.7025_0128_best_unet.pth")),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run U-Net inference and save segmentation visualizations.")
    parser.add_argument("--checkpoint", type=Path, default="E:/DWSLNet-main/voc12/checkpoints/DWSL_bestiou_0.4382_0344_best_unet.pth", help="Path to the trained checkpoint.")
    parser.add_argument("--checkpoints", type=Path, nargs="*", default=None, help="Optional multiple checkpoints to run sequentially.")
    parser.add_argument("--checkpoint-list-txt", type=Path, default=None, help="Optional txt list for batch inference. Each line: '<model_name> <checkpoint_path>' or '<checkpoint_path>'.")
    parser.add_argument("--model-names", type=str, nargs="*", default=None, help="Optional model names for --checkpoints, same length.")
    parser.add_argument("--mapper-txt", type=Path, default=Path("E:/DWSLNet-main/voc12/mapper.txt"))
    parser.add_argument("--mask-dir", type=Path,default=f"F:/val/DWSL", help="Directory containing png pseudo masks.")
    parser.add_argument("--output-dir", type=Path, default=Path("infer_results"), help="Directory to save visualization results.")
    parser.add_argument("--model-name", type=str, default="DWSL", help="Model name used in output filenames.")
    parser.add_argument("--in-channels", type=int, default=10, help="Input channel count.")
    parser.add_argument("--base-channels", type=int, default=32, help="Base channel width of U-Net.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate of U-Net.")
    parser.add_argument("--stats-path", type=str, default=None, help="Optional normalization stats npz path.")
    parser.add_argument("--threshold", type=float, default=None, help="Override prediction threshold. Defaults to checkpoint best_threshold or 0.5.")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of samples to visualize. Defaults to all samples.")
    parser.add_argument(
        "--rgb-bands",
        type=int,
        nargs=3,
        default=(1, 2, 3),
        help="Three channel indices used for RGB visualization, zero-based.",
    )
    return parser.parse_args()


def load_model(checkpoint_path: Path, in_channels: int, base_channels: int, dropout: float, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = UNet(
        in_channels=in_channels,
        num_classes=1,
        base_channels=base_channels,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def prepare_image(image_path: str, in_channels: int, normalizer=None):
    image = np.asarray(read_multispectral_image(image_path))
    image = np.transpose(image, (2, 0, 1))
    raw_image = image.copy()
    if in_channels == 9:
        image = image[:-1, :, :]
    image_tensor = torch.from_numpy(image).float()
    if normalizer is not None:
        image_tensor = normalizer(image_tensor)
    return image_tensor, raw_image


def make_rgb_preview(raw_image: np.ndarray, rgb_bands: Sequence[int]) -> np.ndarray:
    max_band = raw_image.shape[0] - 1
    bands = [min(max(int(b), 0), max_band) for b in rgb_bands]
    rgb = raw_image[bands, :, :].transpose(1, 2, 0).astype(np.float32)
    rgb_min = rgb.min(axis=(0, 1), keepdims=True)
    rgb_max = rgb.max(axis=(0, 1), keepdims=True)
    rgb = (rgb - rgb_min) / np.clip(rgb_max - rgb_min, a_min=1e-6, a_max=None)
    return rgb


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=(1.0, 0.0, 0.0), alpha: float = 0.35) -> np.ndarray:
    overlay = rgb.copy()
    color_arr = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    mask = mask.astype(bool)
    overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * color_arr[0, 0]
    return np.clip(overlay, 0.0, 1.0)


def sanitize_name(name: str) -> str:
    sanitized = "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in name)
    return sanitized.strip("_") or "sample"


def save_array_image(
    save_path: Path,
    image: np.ndarray,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(save_path, image, cmap=cmap, vmin=vmin, vmax=vmax)


def save_visualizations(
    output_root: Path,
    sample_index: int,
    sample_name: str,
    rgb: np.ndarray,
    prob_map: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: Optional[np.ndarray],
) -> Path:
    sample_dir = output_root / f"{sample_index:03d}_{sanitize_name(sample_name)}"
    save_array_image(sample_dir / "rgb.png", rgb)
    save_array_image(sample_dir / "prob.png", prob_map, cmap="jet", vmin=0.0, vmax=1.0)
    save_array_image(sample_dir / "pred_mask.png", pred_mask, cmap="gray", vmin=0.0, vmax=1.0)
    save_array_image(sample_dir / "overlay.png", overlay_mask(rgb, pred_mask))

    if gt_mask is not None:
        save_array_image(sample_dir / "gt_mask.png", gt_mask, cmap="gray", vmin=0.0, vmax=1.0)

    return sample_dir


def build_output_stem(model_name: str, checkpoint_path: Path) -> str:
    safe_model_name = "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in model_name)
    timestamp = datetime.now().strftime("%H%M")
    return f"{safe_model_name}_infer_{checkpoint_path.stem}_{timestamp}"


def resolve_runs(args: argparse.Namespace):
    _ = args
    runs = list(DEFAULT_ABLATION_RUNS)
    missing = [str(ckpt) for _, ckpt in runs if not ckpt.exists()]
    if missing:
        raise FileNotFoundError("Some hard-coded checkpoints do not exist:\n" + "\n".join(missing))
    if not runs:
        raise RuntimeError("No hard-coded checkpoints configured.")
    return runs


def run_single_infer(
    args: argparse.Namespace,
    device: torch.device,
    normalizer,
    samples,
    model_name: str,
    checkpoint_path: Path,
) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model, checkpoint = load_model(
        checkpoint_path=checkpoint_path,
        in_channels=args.in_channels,
        base_channels=args.base_channels,
        dropout=args.dropout,
        device=device,
    )

    threshold = args.threshold
    if threshold is None:
        threshold = float(checkpoint.get("best_threshold", 0.5))

    output_root = args.output_dir / build_output_stem(model_name, checkpoint_path)
    output_root.mkdir(parents=True, exist_ok=True)
    pred_mask_root = output_root / "pred_mask_run_name"
    pred_mask_root.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Model: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Saving results to: {output_root}")

    for idx, sample in enumerate(samples, start=1):
        image_tensor, raw_image = prepare_image(sample.image_path, args.in_channels, normalizer=normalizer)
        input_tensor = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            prob_map = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()

        pred_mask = (prob_map >= threshold).astype(np.float32)
        rgb = make_rgb_preview(raw_image, args.rgb_bands)
        pred_mask_uint8 = (pred_mask > 0.5).astype(np.uint8) * 255
        pred_mask_path = pred_mask_root / f"{sample.img_name}.png"
        Image.fromarray(pred_mask_uint8, mode="L").save(pred_mask_path)

        gt_mask = None
        if sample.mask_path:
            gt_mask = load_binary_mask(sample.mask_path)[0].numpy()

        sample_dir = save_visualizations(
            output_root=output_root,
            sample_index=idx,
            sample_name=sample.img_name,
            rgb=rgb,
            prob_map=prob_map,
            pred_mask=pred_mask,
            gt_mask=gt_mask,
        )
        print(f"[{idx:03d}/{len(samples):03d}] saved {sample_dir}")

    print(f"Per-image masks (run naming) saved to: {pred_mask_root}")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = resolve_runs(args)

    normalizer = None
    if args.stats_path:
        normalizer = TorchvisionNormalize10Bands(stats_path=args.stats_path, mode=args.in_channels)

    samples = build_segmentation_samples(args.mapper_txt, mask_dir=args.mask_dir)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    if not samples:
        raise RuntimeError("No samples found for inference.")
    print(f"Resolved {len(runs)} model(s) for inference.")
    for run_idx, (model_name, checkpoint_path) in enumerate(runs, start=1):
        print(f"\n=== Run {run_idx}/{len(runs)} ===")
        run_single_infer(
            args=args,
            device=device,
            normalizer=normalizer,
            samples=samples,
            model_name=model_name,
            checkpoint_path=checkpoint_path,
        )


if __name__ == "__main__":
    main()
