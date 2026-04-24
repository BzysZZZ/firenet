import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader


DEFAULT_MODEL_ORDER = [
    "cls_only",
    "full",
    "cam_only",
    "no_mean_cam",
    "no_phy",
    "swir_nbr",
]

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy", ".npz"}
ID_PATTERN = re.compile(r"(loc[\w-]*)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Binarize ablation CAMs with Otsu for file2 list, then train U-Net "
            "sequentially using generated masks."
        )
    )
    parser.add_argument(
        "--file-list",
        type=Path,
        default=Path("E:/DWSLNet-main/voc12/files2.txt"),
        help="Path to file2.txt (97 ids).",
    )
    parser.add_argument(
        "--cam-root",
        type=Path,
        default=Path("E:/DWSLNet-main/val/ablation_cam"),
        help="Root dir containing one subdir per model (e.g., cls_only/full/...).",
    )
    parser.add_argument(
        "--binary-root",
        type=Path,
        default=Path("E:/DWSLNet-main/val/ablation_otsu"),
        help="Output root for binary labels. Each model will be saved to binary_root/<model>/.",
    )
    parser.add_argument(
        "--mapper-txt",
        type=Path,
        default=Path("E:/DWSLNet-main/voc12/mapper.txt"),
        help="Path to mapper.txt used by train_unet.py.",
    )
    parser.add_argument(
        "--train-output-root",
        type=Path,
        default=Path("E:/DWSLNet-main/voc12/checkpoints_unet_ablation"),
        help="Root output dir for six sequential U-Net runs.",
    )
    parser.add_argument(
        "--model-order",
        type=str,
        nargs="+",
        default=list(DEFAULT_MODEL_ORDER),
        help="Ablation model order for both binarization and sequential training.",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--in-channels", type=int, default=10)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-path", type=str, default=None)
    parser.add_argument(
        "--cam-source",
        type=str,
        default="model",
        choices=["model", "file"],
        help="CAM source: 'model' = generate from ablation checkpoints; 'file' = read from cam-root.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Only do Otsu binarization; skip sequential U-Net training.",
    )
    return parser.parse_args()


def parse_ids_from_file_list(file_list: Path) -> List[str]:
    if not file_list.exists():
        raise FileNotFoundError(f"file list not found: {file_list}")
    ids: List[str] = []
    with file_list.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = ID_PATTERN.search(line)
            if match is None:
                continue
            ids.append(match.group(1))
    deduped = list(dict.fromkeys(ids))
    if not deduped:
        raise RuntimeError(f"no valid loc ids parsed from: {file_list}")
    return deduped


def normalize_cam(cam: np.ndarray) -> np.ndarray:
    cam = np.asarray(cam, dtype=np.float32)
    cam_min = float(cam.min())
    cam_max = float(cam.max())
    if cam_max - cam_min < 1e-8:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam - cam_min) / (cam_max - cam_min)


def otsu_binarize(cam: np.ndarray) -> np.ndarray:
    cam = normalize_cam(cam)
    cam_uint8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    hist = np.bincount(cam_uint8.ravel(), minlength=256).astype(np.float64)
    total = int(cam_uint8.size)
    prob = hist / max(total, 1)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = float(mu[-1])
    sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    threshold = int(np.argmax(sigma_b))
    return (cam_uint8 > threshold).astype(np.uint8)


def extract_id(text: str) -> Optional[str]:
    match = ID_PATTERN.search(text)
    if match is None:
        return None
    return match.group(1)


def load_cam(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        if "cam" in data:
            arr = data["cam"]
        else:
            keys = list(data.keys())
            if not keys:
                raise RuntimeError(f"npz has no arrays: {path}")
            arr = data[keys[0]]
    else:
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0

    arr = np.asarray(arr, dtype=np.float32)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2:
        raise RuntimeError(f"CAM must be 2D after squeeze, got {arr.shape} from {path}")
    return arr


def build_cam_index(cam_dir: Path) -> Dict[str, Path]:
    if not cam_dir.exists():
        raise FileNotFoundError(f"cam dir not found: {cam_dir}")
    index: Dict[str, Path] = {}
    for path in cam_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        cam_id = extract_id(path.stem)
        if cam_id is None:
            cam_id = extract_id(path.name)
        if cam_id is None or cam_id in index:
            continue
        index[cam_id] = path
    return index


def binarize_one_model(model_name: str, cam_dir: Path, out_dir: Path, target_ids: Sequence[str]) -> Dict[str, int]:
    cam_index = build_cam_index(cam_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = 0
    saved = 0
    for img_id in target_ids:
        src = cam_index.get(img_id)
        if src is None:
            missing += 1
            continue
        cam = normalize_cam(load_cam(src))
        if model_name == "no_phy":
            cam = 1.0 - cam
        binary = otsu_binarize(cam)
        save_path = out_dir / f"{img_id}.png"
        Image.fromarray((binary * 255).astype(np.uint8), mode="L").save(save_path)
        saved += 1
    return {"saved": saved, "missing": missing, "total": len(target_ids)}


def select_experiments(model_order: Sequence[str]):
    from step.ablation_cam import VISUAL_EXPERIMENT_LIST

    exp_map = {exp["display_name"]: exp for exp in VISUAL_EXPERIMENT_LIST}
    selected = []
    for name in model_order:
        if name not in exp_map:
            raise KeyError(
                f"Model '{name}' not found in VISUAL_EXPERIMENT_LIST. "
                f"Available: {list(exp_map.keys())}"
            )
        selected.append(exp_map[name])
    return selected


def binarize_from_models(
    model_order: Sequence[str],
    file_list: Path,
    binary_root: Path,
    num_workers: int,
    target_ids: Sequence[str],
) -> Dict[str, Dict[str, int]]:
    import voc12.datasetloader
    from step.ablation_cam import build_models

    target_set = set(target_ids)
    selected_experiments = select_experiments(model_order)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaded_pairs = build_models(device, experiment_list=selected_experiments)
    loaded_map = {name: model for name, model in loaded_pairs}
    missing_ckpt = [name for name in model_order if name not in loaded_map]
    if missing_ckpt:
        raise FileNotFoundError(f"Missing checkpoints for models: {missing_ckpt}")

    for model_name in model_order:
        (binary_root / model_name).mkdir(parents=True, exist_ok=True)

    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF(str(file_list))
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    seen_ids = set()
    saved_counts = {name: 0 for name in model_order}
    with torch.no_grad():
        for pack in dataloader:
            img_path = pack["name"][0]
            img_id = voc12.datasetloader.mapper_path_to_img_dict_based(img_path)
            if img_id is None or img_id not in target_set:
                continue

            img = pack["img"].to(device)
            raw_img = pack["raw_img"].to(device)

            for model_name in model_order:
                model = loaded_map[model_name]
                outputs = model(img, raw_img)
                guided_cam = outputs[5][0, 0].detach().cpu().numpy()
                guided_cam = normalize_cam(guided_cam)
                if model_name == "no_phy":
                    guided_cam = 1.0 - guided_cam
                binary = otsu_binarize(guided_cam)
                save_path = binary_root / model_name / f"{img_id}.png"
                Image.fromarray((binary * 255).astype(np.uint8), mode="L").save(save_path)
                saved_counts[model_name] += 1

            seen_ids.add(img_id)
            if len(seen_ids) % 20 == 0:
                print(f"[BIN-MODEL] processed ids: {len(seen_ids)}/{len(target_set)}")

    missing_ids = target_set - seen_ids
    summary = {}
    for model_name in model_order:
        summary[model_name] = {
            "saved": saved_counts[model_name],
            "missing": len(missing_ids),
            "total": len(target_ids),
        }
    if missing_ids:
        print(f"Warning: {len(missing_ids)} target ids not found in dataloader list.")
    return summary


def run_unet_train(args: argparse.Namespace, model_name: str, mask_dir: Path) -> None:
    model_out = args.train_output_root / model_name
    model_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "E:/DWSLNet-main/voc12/train_Unet1_ablation.py",
        "--mapper-txt",
        str(args.mapper_txt),
        "--mask-dir",
        str(mask_dir),
        "--output-dir",
        str(model_out),
        "--model-name",
        model_name,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--val-ratio",
        str(args.val_ratio),
        "--in-channels",
        str(args.in_channels),
        "--base-channels",
        str(args.base_channels),
        "--dropout",
        str(args.dropout),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
    ]
    if args.stats_path:
        cmd.extend(["--stats-path", str(args.stats_path)])

    print(f"\n[TRAIN] {model_name}")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    target_ids = parse_ids_from_file_list(args.file_list)
    print(f"Loaded target ids from {args.file_list}: {len(target_ids)}")

    summary = []
    if args.cam_source == "model":
        stats_map = binarize_from_models(
            model_order=args.model_order,
            file_list=args.file_list,
            binary_root=args.binary_root,
            num_workers=args.num_workers,
            target_ids=target_ids,
        )
        for model_name in args.model_order:
            out_dir = args.binary_root / model_name
            stats = stats_map[model_name]
            summary.append((model_name, stats))
            print(
                f"[BIN] {model_name}: saved={stats['saved']} missing={stats['missing']} total={stats['total']} "
                f"-> {out_dir}"
            )
    else:
        for model_name in args.model_order:
            cam_dir = args.cam_root / model_name
            out_dir = args.binary_root / model_name
            stats = binarize_one_model(model_name, cam_dir, out_dir, target_ids)
            summary.append((model_name, stats))
            print(
                f"[BIN] {model_name}: saved={stats['saved']} missing={stats['missing']} total={stats['total']} "
                f"-> {out_dir}"
            )

    print("\nBinarization summary:")
    for model_name, stats in summary:
        print(
            f"- {model_name}: saved={stats['saved']}, missing={stats['missing']}, total={stats['total']}"
        )

    if args.skip_train:
        print("\nSkip training (--skip-train).")
        return

    for model_name in args.model_order:
        mask_dir = args.binary_root / model_name
        png_count = len(list(mask_dir.glob("*.png")))
        if png_count == 0:
            raise RuntimeError(f"No binary masks found for {model_name}: {mask_dir}")
        run_unet_train(args, model_name, mask_dir)

    print("\nAll six sequential U-Net trainings completed.")


if __name__ == "__main__":
    main()
