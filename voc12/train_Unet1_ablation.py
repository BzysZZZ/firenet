import argparse
import random
from datetime import datetime
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

try:
    from seg_dataset import (
        MultispectralSegmentationDataset,
        SegmentationSample,
        TorchvisionNormalize10Bands,
        build_segmentation_samples,
    )
except ImportError:
    from dataset import (
        MultispectralSegmentationDataset,
        SegmentationSample,
        TorchvisionNormalize10Bands,
        build_segmentation_samples,
    )
from unet import UNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_dataset(
    items: Sequence[SegmentationSample], val_ratio: float, seed: int
) -> Tuple[List[SegmentationSample], List[SegmentationSample]]:
    items = list(items)
    rng = random.Random(seed)
    rng.shuffle(items)

    if len(items) < 2:
        return items, []

    val_count = max(1, int(len(items) * val_ratio))
    val_count = min(val_count, len(items) - 1)
    val_items = items[:val_count]
    train_items = items[val_count:]
    return train_items, val_items


def compute_iou_from_logits(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    iou = (intersection + 1e-6) / (union + 1e-6)
    return float(iou.mean().item())


def compute_iou_from_probs(probs: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    preds = (probs >= threshold).float()
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    iou = (intersection + 1e-6) / (union + 1e-6)
    return float(iou.mean().item())


def dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    probs = probs.reshape(probs.size(0), -1)
    targets = targets.reshape(targets.size(0), -1)
    intersection = (probs * targets).sum(dim=1)
    denominator = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        dice_loss = dice_loss_from_logits(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0

    for batch in loader:
        images = batch["img"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    if len(loader.dataset) == 0:
        return 0.0, 0.0, 0.5

    model.eval()
    running_loss = 0.0
    probs_list = []
    masks_list = []

    for batch in loader:
        images = batch["img"].to(device)
        masks = batch["mask"].to(device)

        logits = model(images)
        loss = criterion(logits, masks)
        probs = torch.sigmoid(logits)

        running_loss += loss.item() * images.size(0)
        probs_list.append(probs.detach().cpu())
        masks_list.append(masks.detach().cpu())

    dataset_size = len(loader.dataset)
    all_probs = torch.cat(probs_list, dim=0)
    all_masks = torch.cat(masks_list, dim=0)

    best_iou = -1.0
    best_threshold = 0.5
    for threshold in np.arange(0.1, 0.91, 0.05):
        iou = compute_iou_from_probs(all_probs, all_masks, threshold=float(threshold))
        if iou > best_iou:
            best_iou = iou
            best_threshold = float(threshold)

    return running_loss / dataset_size, best_iou, best_threshold


def save_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
    epoch: int,
    val_iou: float,
    best_threshold: float,
    model_name: str,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_iou": val_iou,
            "best_threshold": best_threshold,
            "model_name": model_name,
        },
        checkpoint_path,
    )


def save_training_curves(
    curve_path: Path,
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    val_ious: Sequence[float],
) -> None:
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(train_losses) + 1))

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    line1 = ax1.plot(epochs, train_losses, label="Train Loss", color="tab:blue", linewidth=2)
    line2 = ax1.plot(epochs, val_losses, label="Val Loss", color="tab:orange", linewidth=2)
    line3 = ax2.plot(epochs, val_ious, label="Val IoU", color="tab:green", linewidth=2)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax2.set_ylabel("IoU")
    ax1.set_title("Training Loss and Validation IoU")
    ax1.grid(True, linestyle="--", alpha=0.4)

    lines = line1 + line2 + line3
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")

    fig.tight_layout()
    plt.savefig(curve_path, dpi=200, bbox_inches="tight")
    plt.close()


def build_output_stem(model_name: str, best_iou: float, run_time: datetime) -> str:
    safe_model_name = "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in model_name)
    timestamp = run_time.strftime("%H%M")
    return f"{safe_model_name}_bestiou_{best_iou:.4f}_{timestamp}"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net with multispectral images and pseudo masks.")
    parser.add_argument("--mapper-txt", type=Path, default=f"E:/DWSLNet-main/voc12/mapper.txt", help="mapper.txt storing image id to image path.")
    parser.add_argument("--mask-dir", type=Path,default=f"F:/val/gradpp", help="Directory containing png pseudo masks.")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"), help="Checkpoint save folder.")
    parser.add_argument("--model-name", type=str, default="gradpp", help="Model name used in output filenames.")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--in-channels", type=int, default=10, help="Input multispectral channel count.")
    parser.add_argument("--num-classes", type=int, default=1, help="Output class count. Current dataset expects binary masks.")
    parser.add_argument("--base-channels", type=int, default=32, help="Base channel width of U-Net.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate in deeper layers.")
    parser.add_argument("--stats-path", type=str, default=None, help="Optional npz stats path for 10-band normalization.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.num_classes != 1:
        raise NotImplementedError("Current training script expects binary png masks, so --num-classes must be 1.")

    samples = build_segmentation_samples(args.mapper_txt, mask_dir=args.mask_dir)
    train_samples, val_samples = split_dataset(samples, args.val_ratio, args.seed)
    if not train_samples:
        raise RuntimeError("Training split is empty. Increase the number of samples or reduce val_ratio.")

    normalizer = None
    if args.stats_path:
        normalizer = TorchvisionNormalize10Bands(stats_path=args.stats_path, mode=args.in_channels)

    train_dataset = MultispectralSegmentationDataset(
        train_samples,
        normalizer=normalizer,
        mode=args.in_channels,
        augment=True,
    )
    val_dataset = MultispectralSegmentationDataset(
        val_samples,
        normalizer=normalizer,
        mode=args.in_channels,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        base_channels=args.base_channels,
        dropout=args.dropout,
    ).to(device)

    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = Adam(model.parameters(), lr=args.lr)

    best_val_iou = -1.0
    best_threshold = 0.5
    best_epoch = 0
    train_loss_history: List[float] = []
    val_loss_history: List[float] = []
    val_iou_history: List[float] = []
    checkpoint_tmp_path = args.output_dir / "best_unet_tmp.pth"

    print(f"Device: {device}")
    print(f"Total samples: {len(samples)}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_iou, val_threshold = evaluate(model, val_loader, criterion, device)
        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)
        val_iou_history.append(val_iou)

        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_iou={val_iou:.4f} "
            f"best_thr={val_threshold:.2f}"
        )

        if not val_samples:
            best_val_iou = val_iou
            best_threshold = val_threshold
            best_epoch = epoch
            save_checkpoint(model, checkpoint_tmp_path, epoch, val_iou, val_threshold, args.model_name)
            continue

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_threshold = val_threshold
            best_epoch = epoch
            save_checkpoint(model, checkpoint_tmp_path, epoch, val_iou, val_threshold, args.model_name)

    run_time = datetime.now()
    output_stem = build_output_stem(args.model_name, best_val_iou, run_time)
    final_checkpoint_path = args.output_dir / f"{output_stem}_best_unet.pth"
    final_curve_path = args.output_dir / f"{output_stem}_training_curves.png"

    if checkpoint_tmp_path.exists():
        checkpoint = torch.load(checkpoint_tmp_path, map_location="cpu")
        checkpoint["best_epoch"] = best_epoch
        torch.save(checkpoint, final_checkpoint_path)
        checkpoint_tmp_path.unlink()

    if val_samples:
        print(f"Best val IoU: {best_val_iou:.4f}")
        print(f"Best threshold: {best_threshold:.2f}")
    else:
        print("Validation split is empty, checkpoint overwritten each epoch.")
    save_training_curves(final_curve_path, train_loss_history, val_loss_history, val_iou_history)
    print(f"Best epoch: {best_epoch}")
    print(f"Training curves saved to: {final_curve_path}")
    print(f"Checkpoint saved to: {final_checkpoint_path}")


if __name__ == "__main__":
    main()
