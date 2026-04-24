from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


VIS_NAMES = [
    "loc7_000319",
    "loc4_000255",
    "loc4_000183",
    "loc4_000126",
    "loc21_001139",
    "loc1_000004",
]

SAMPLE_FOLDERS = [
    "087_loc7_000319",
    "082_loc4_000255",
    "079_loc4_000183",
    "076_loc4_000126",
    "030_loc21_001139",
    "013_loc1_000004",
]

RUN_DIRS = [
    Path(r"E:/DWSLNet-main/voc12/infer_results/cls_only_infer_cls_only_bestiou_0.8047_0121_best_unet_0200"),
    Path(r"E:/DWSLNet-main/voc12/infer_results/full_infer_full_bestiou_0.5822_0122_best_unet_0200"),
    Path(r"E:/DWSLNet-main/voc12/infer_results/cam_only_infer_cam_only_bestiou_0.6633_0124_best_unet_0200"),
    Path(r"E:/DWSLNet-main/voc12/infer_results/no_mean_cam_infer_no_mean_cam_bestiou_0.4040_0125_best_unet_0200"),
    Path(r"E:/DWSLNet-main/voc12/infer_results/no_phy_infer_no_phy_bestiou_0.6562_0127_best_unet_0201"),
    Path(r"E:/DWSLNet-main/voc12/infer_results/swir_nbr_infer_swir_nbr_bestiou_0.7025_0128_best_unet_0201"),
]
RUN_LABELS = [
    "cls_only",
    "full",
    "cam_only",
    "no_mean_cam",
    "no_phy",
    "swir_nbr",
]
RGB_DIR = Path(r"F:/val/visual/rgb_png")
LABEL_DIR = Path(r"F:/val/label")

SAVE_PATH = Path(r"E:/DWSLNet-main/voc12/infer_results/unet_ablation_concat.png")
PAD = 4
PLACEHOLDER_TEXT = "MISSING"


def discover_run_dirs(infer_root: Path) -> List[Path]:
    run_dirs = [p for p in infer_root.iterdir() if p.is_dir()]
    run_dirs.sort(key=lambda p: p.name.lower())
    return run_dirs


def find_image_in_run(run_dir: Path, img_name: str) -> Optional[Path]:
    # Preferred location from infer_unet.py
    direct = run_dir / "pred_mask_run_name" / f"{img_name}.png"
    if direct.exists():
        return direct

    # Fallback: nested sample folder like 001_loc7_000319/pred_mask.png
    suffix = f"_{img_name}"
    candidates = []
    for entry in run_dir.iterdir():
        if entry.is_dir() and entry.name.endswith(suffix):
            mask = entry / "pred_mask.png"
            if mask.exists():
                candidates.append(mask)
    if candidates:
        candidates.sort(key=lambda p: p.as_posix())
        return candidates[0]

    # Extra fallback: name.png in run root
    root_png = run_dir / f"{img_name}.png"
    if root_png.exists():
        return root_png
    return None


def find_image_in_run_by_folder(run_dir: Path, sample_folder: str) -> Optional[Path]:
    p = run_dir / sample_folder / "pred_mask.png"
    if p.exists():
        return p
    return None


def find_label_image(img_name: str) -> Optional[Path]:
    p = LABEL_DIR / f"{img_name}.png"
    if p.exists():
        return p
    return None


def find_rgb_image(img_name: str) -> Optional[Path]:
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        p = RGB_DIR / f"{img_name}{ext}"
        if p.exists():
            return p
    return None


def load_grid(
    names: Sequence[str],
    sample_folders: Optional[Sequence[str]],
    run_dirs: Sequence[Path],
) -> Tuple[List[List[Optional[Image.Image]]], int, int]:
    grid: List[List[Optional[Image.Image]]] = []
    widths: List[int] = []
    heights: List[int] = []

    for name in names:
        row: List[Optional[Image.Image]] = []
        row_idx = len(grid)
        folder_name = None
        if sample_folders is not None:
            folder_name = sample_folders[row_idx]

        # First column: RGB
        rgb_path = find_rgb_image(name)
        if rgb_path is not None and rgb_path.exists():
            try:
                rgb_im = Image.open(rgb_path).convert("RGB")
                row.append(rgb_im)
                widths.append(rgb_im.width)
                heights.append(rgb_im.height)
            except Exception:
                row.append(None)
        else:
            row.append(None)

        # Second column: Label
        label_path = find_label_image(name)
        if label_path is not None and label_path.exists():
            try:
                label_im = Image.open(label_path).convert("RGB")
                row.append(label_im)
                widths.append(label_im.width)
                heights.append(label_im.height)
            except Exception:
                row.append(None)
        else:
            row.append(None)

        for run_dir in run_dirs:
            p = None
            if folder_name:
                p = find_image_in_run_by_folder(run_dir, folder_name)
            if p is None:
                p = find_image_in_run(run_dir, name)
            if p is not None and p.exists():
                try:
                    im = Image.open(p).convert("RGB")
                    row.append(im)
                    widths.append(im.width)
                    heights.append(im.height)
                except Exception:
                    row.append(None)
            else:
                row.append(None)
        grid.append(row)

    if not widths or not heights:
        raise RuntimeError("No valid image found. Check infer-root and target names.")
    return grid, min(widths), min(heights)


def make_placeholder(width: int, height: int, text: str) -> Image.Image:
    im = Image.new("RGB", (width, height), (210, 210, 210))
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", size=max(12, width // 15))
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(((width - tw) // 2, (height - th) // 2), text, fill=(80, 80, 80), font=font)
    return im


def concat_grid(
    names: Sequence[str],
    run_dirs: Sequence[Path],
    run_labels: Sequence[str],
    grid: Sequence[Sequence[Optional[Image.Image]]],
    cell_w: int,
    cell_h: int,
    pad: int,
    placeholder_text: str,
    save_path: Path,
) -> None:
    cols = 2 + len(run_labels)
    rows = len(names)
    bottom_h = max(56, cell_h // 5)
    row_label_w = 0
    full_w = cols * cell_w + max(cols - 1, 0) * pad
    full_h = rows * cell_h + max(rows - 1, 0) * pad + bottom_h

    canvas = Image.new("RGB", (full_w, full_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    placeholder = make_placeholder(cell_w, cell_h, placeholder_text)

    try:
        number_font = ImageFont.truetype("arial.ttf", size=max(16, cell_h // 10))
    except Exception:
        number_font = ImageFont.load_default()

    # Rows: images
    for r, _ in enumerate(names):
        y = r * (cell_h + pad)

        for c in range(cols):
            im = grid[r][c]
            tile = placeholder if im is None else im.resize((cell_w, cell_h), Image.BILINEAR)
            x = row_label_w + c * (cell_w + pad)
            canvas.paste(tile, (x, y))

    # Bottom numbering
    for c in range(cols):
        text = f"({c + 1})"
        x0 = row_label_w + c * (cell_w + pad)
        cx = x0 + cell_w // 2
        y = rows * cell_h + max(rows - 1, 0) * pad + (bottom_h // 4)
        bbox = draw.textbbox((0, 0), text, font=number_font)
        tw = bbox[2] - bbox[0]
        draw.text((cx - tw // 2, y), text, fill=(0, 0, 0), font=number_font)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)


def main() -> None:
    names = VIS_NAMES
    sample_folders = SAMPLE_FOLDERS
    run_dirs = RUN_DIRS
    run_labels = RUN_LABELS

    if len(sample_folders) != len(names):
        raise ValueError(
            f"Length mismatch: names={len(names)} but sample-folders={len(sample_folders)}"
        )
    if len(run_labels) != len(run_dirs):
        raise ValueError(
            f"Length mismatch: run-dirs={len(run_dirs)} but run-labels={len(run_labels)}"
        )

    if not run_dirs:
        raise RuntimeError("No valid run directory found.")

    for d in run_dirs:
        if not d.exists():
            raise FileNotFoundError(f"Run dir not found: {d}")

    grid, cell_w, cell_h = load_grid(
        names=names,
        sample_folders=sample_folders,
        run_dirs=run_dirs,
    )
    concat_grid(
        names=names,
        run_dirs=run_dirs,
        run_labels=run_labels,
        grid=grid,
        cell_w=cell_w,
        cell_h=cell_h,
        pad=PAD,
        placeholder_text=PLACEHOLDER_TEXT,
        save_path=SAVE_PATH,
    )
    print(f"Saved: {SAVE_PATH}")
    print(f"Rows: {len(names)}, Cols: {len(run_dirs)}")
    print("Run dirs:")
    for d in run_dirs:
        print(f"- {d}")


if __name__ == "__main__":
    main()
