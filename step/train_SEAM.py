import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from voc12.datasetloader import MultispectralClassificationDatasetMSF, mapper_path_to_img_dict_based


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gap2d(x):
    return F.adaptive_avg_pool2d(x, 1)


def adapt_first_conv(conv, in_channels):
    if conv.in_channels == in_channels:
        return conv

    new_conv = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=False,
    )

    with torch.no_grad():
        if in_channels < conv.in_channels:
            weight = conv.weight[:, :in_channels].clone()
            scale = conv.in_channels / float(in_channels)
            new_conv.weight.copy_(weight * scale)
        else:
            new_conv.weight[:, :conv.in_channels].copy_(conv.weight)
            extra = in_channels - conv.in_channels
            mean_weight = conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight[:, conv.in_channels:].copy_(mean_weight.repeat(1, extra, 1, 1))
    return new_conv


class ResNet50FeatureExtractor(nn.Module):
    def __init__(self, in_channels=10, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        backbone.conv1 = adapt_first_conv(backbone.conv1, in_channels)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x):
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return {"layer1": f1, "layer2": f2, "layer3": f3, "layer4": f4}


class SEAMRefiner(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, kernel_size=1, bias=True),
        )

    def forward(self, feat, cam):
        attn = torch.sigmoid(self.spatial(feat))
        refined = cam * (1.0 + attn)
        return refined, attn


class SEAMNet(nn.Module):
    def __init__(self, in_channels=10, pretrained=True):
        super().__init__()
        self.backbone = ResNet50FeatureExtractor(in_channels=in_channels, pretrained=pretrained)
        self.dropout = nn.Dropout2d(p=0.1)
        self.classifier = nn.Conv2d(2048, 1, kernel_size=1, bias=False)
        self.refiner = SEAMRefiner(2048)

    def forward(self, x):
        features = self.backbone(x)
        feat4 = self.dropout(features["layer4"])
        logits_map = self.classifier(gap2d(feat4))
        logits = logits_map.view(logits_map.size(0), -1)

        cam = F.conv2d(feat4, self.classifier.weight)
        cam = F.relu(cam)
        refined_cam, attn = self.refiner(feat4, cam)
        return logits, features, cam, refined_cam, attn

    def generate_cam(self, x):
        logits, _, cam, refined_cam, _ = self.forward(x)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        refined_cam = F.interpolate(refined_cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        refined_cam = normalize_cam_tensor(refined_cam)
        return refined_cam, logits.detach()


def normalize_cam_tensor(cam):
    cam_min = cam.amin(dim=(2, 3), keepdim=True)
    cam_max = cam.amax(dim=(2, 3), keepdim=True)
    return (cam - cam_min) / (cam_max - cam_min + 1e-8)


def classification_loss(logits, labels):
    labels = labels.float().view(-1, 1)
    return F.binary_cross_entropy_with_logits(logits, labels)


def equivariant_regularization_loss(cam_a, cam_b):
    cam_a = normalize_cam_tensor(cam_a)
    cam_b = normalize_cam_tensor(cam_b)
    return F.mse_loss(cam_a, cam_b)


def ecr_loss(base_cam, refined_cam):
    base_cam = normalize_cam_tensor(base_cam)
    refined_cam = normalize_cam_tensor(refined_cam)
    return F.l1_loss(refined_cam, base_cam)


@dataclass
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    in_channels: int
    num_workers: int
    pretrained: bool
    train_list: str
    val_list: str
    eval_list: str
    label_dir: str
    output_dir: str
    lambda_er: float
    lambda_ecr: float


def build_dataloaders(cfg):
    train_dataset = MultispectralClassificationDatasetMSF(cfg.train_list, mode=cfg.in_channels)
    val_dataset = MultispectralClassificationDatasetMSF(cfg.val_list, mode=cfg.in_channels)
    eval_dataset = MultispectralClassificationDatasetMSF(cfg.eval_list, mode=cfg.in_channels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader, eval_loader


def train_one_epoch(model, loader, optimizer, device, cfg):
    model.train()
    total_loss = 0.0
    total_cls = 0.0
    total_er = 0.0
    total_ecr = 0.0

    for pack in loader:
        img = pack["img"].to(device)
        label = pack["label"].to(device).float().view(-1, 1)
        img_flip = torch.flip(img, dims=[3])

        optimizer.zero_grad()

        logits, _, cam, refined_cam, _ = model(img)
        logits_flip, _, cam_flip, refined_cam_flip, _ = model(img_flip)

        cls_loss = 0.5 * (
            classification_loss(logits, label) + classification_loss(logits_flip, label)
        )

        refined_cam_up = F.interpolate(refined_cam, size=img.shape[-2:], mode="bilinear", align_corners=False)
        refined_cam_flip_up = F.interpolate(
            refined_cam_flip, size=img.shape[-2:], mode="bilinear", align_corners=False
        )
        refined_cam_flip_restore = torch.flip(refined_cam_flip_up, dims=[3])
        er = equivariant_regularization_loss(refined_cam_up, refined_cam_flip_restore)

        cam_up = F.interpolate(cam, size=img.shape[-2:], mode="bilinear", align_corners=False)
        ecr = ecr_loss(cam_up, refined_cam_up)

        loss = cls_loss + cfg.lambda_er * er + cfg.lambda_ecr * ecr
        loss.backward()
        optimizer.step()

        batch_size = img.size(0)
        total_loss += loss.item() * batch_size
        total_cls += cls_loss.item() * batch_size
        total_er += er.item() * batch_size
        total_ecr += ecr.item() * batch_size

    denom = max(len(loader.dataset), 1)
    return {
        "loss": total_loss / denom,
        "cls_loss": total_cls / denom,
        "er_loss": total_er / denom,
        "ecr_loss": total_ecr / denom,
    }


@torch.no_grad()
def validate_classifier(model, loader, device, cfg):
    model.eval()
    total_loss = 0.0
    probs_all = []
    labels_all = []

    for pack in loader:
        img = pack["img"].to(device)
        label = pack["label"].to(device).float().view(-1, 1)
        logits, _, cam, refined_cam, _ = model(img)

        cls_loss = classification_loss(logits, label)
        cam_up = F.interpolate(cam, size=img.shape[-2:], mode="bilinear", align_corners=False)
        refined_up = F.interpolate(refined_cam, size=img.shape[-2:], mode="bilinear", align_corners=False)
        reg_loss = cfg.lambda_ecr * ecr_loss(cam_up, refined_up)
        loss = cls_loss + reg_loss

        total_loss += loss.item() * img.size(0)
        probs_all.append(torch.sigmoid(logits).cpu())
        labels_all.append(label.cpu())

    probs = torch.cat(probs_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    preds = (probs >= 0.5).float()
    acc = (preds.eq(labels)).float().mean().item()
    return total_loss / max(len(loader.dataset), 1), acc


def normalize_cam_np(cam):
    cam = np.asarray(cam, dtype=np.float32)
    cam_min = float(cam.min())
    cam_max = float(cam.max())
    if cam_max - cam_min < 1e-8:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam - cam_min) / (cam_max - cam_min)


def otsu_binarize(cam):
    cam = normalize_cam_np(cam)
    cam_uint8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    hist = np.bincount(cam_uint8.ravel(), minlength=256).astype(np.float64)
    prob = hist / max(cam_uint8.size, 1)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    threshold = int(np.argmax(sigma_b))
    return (cam_uint8 > threshold).astype(np.uint8)


def load_blue_mask(mask_path):
    image = Image.open(mask_path).convert("RGB")
    mask = np.asarray(image, dtype=np.uint8)
    r = mask[:, :, 0].astype(np.int16)
    g = mask[:, :, 1].astype(np.int16)
    b = mask[:, :, 2].astype(np.int16)
    return ((b > 120) & (b > r + 20) & (b > g + 20)).astype(np.uint8)


def calc_metrics(gt, pred):
    gt = gt.flatten().astype(np.uint8)
    pred = pred.flatten().astype(np.uint8)
    cm = confusion_matrix(gt, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp

    oa = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou_bg = tn / (tn + fp + fn) if (tn + fp + fn) > 0 else 0.0
    iou_fire = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    miou = (iou_bg + iou_fire) / 2.0
    fwiou = ((tn + fn) / total) * iou_bg + ((tp + fp) / total) * iou_fire if total > 0 else 0.0
    kappa = cohen_kappa_score(gt, pred) if len(np.unique(gt)) > 1 else np.nan

    return {
        "OA": oa,
        "Kappa": kappa,
        "mIoU": miou,
        "FWIoU": fwiou,
        "IoU_bg": iou_bg,
        "IoU_fire": iou_fire,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def evaluate_cam(model, loader, device, label_dir, summary_path):
    model.eval()
    rows = []

    for pack in loader:
        img = pack["img"].to(device)
        img_path = pack["name"][0]
        img_name = mapper_path_to_img_dict_based(img_path)
        if img_name is None:
            img_name = Path(str(img_path)).stem

        gt_path = Path(label_dir) / f"{img_name}.png"
        if not gt_path.exists():
            continue

        cam, _ = model.generate_cam(img)
        cam_np = cam[0, 0].detach().cpu().numpy()
        pred_mask = otsu_binarize(cam_np)
        gt_mask = load_blue_mask(str(gt_path))

        if pred_mask.shape != gt_mask.shape:
            pred_mask = np.asarray(
                Image.fromarray(pred_mask.astype(np.uint8) * 255).resize(
                    (gt_mask.shape[1], gt_mask.shape[0]),
                    resample=Image.BILINEAR,
                ),
                dtype=np.uint8,
            )
            pred_mask = (pred_mask > 0).astype(np.uint8)

        rows.append({"Filename": img_name, **calc_metrics(gt_mask, pred_mask)})

    if not rows:
        raise RuntimeError("No samples were evaluated in CAM validation.")

    detail_df = pd.DataFrame(rows)
    metric_cols = ["OA", "Kappa", "mIoU", "FWIoU", "IoU_bg", "IoU_fire", "Precision", "Recall", "F1"]
    summary = {col: detail_df[col].mean() for col in metric_cols}
    summary["Model"] = "seam"
    summary_df = pd.DataFrame([summary])
    detail_df.to_csv(summary_path.with_name(summary_path.stem + "_detail.csv"), index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return summary_df


def render_cam_heatmap(cam):
    cam = normalize_cam_np(cam)
    heatmap = np.stack(
        [
            np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0),
            np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0),
            np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)
    return np.clip(heatmap, 0.0, 1.0)


def save_cam_visualizations(model, loader, device, visual_dir):
    model.eval()
    output_dir = Path(visual_dir) / "seam"
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for pack in loader:
        img = pack["img"].to(device)
        img_path = pack["name"][0]
        img_name = mapper_path_to_img_dict_based(img_path)
        if img_name is None:
            img_name = Path(str(img_path)).stem

        cam, _ = model.generate_cam(img)
        cam_np = cam[0, 0].detach().cpu().numpy()
        heatmap = render_cam_heatmap(cam_np)
        Image.fromarray((heatmap * 255.0).astype(np.uint8)).save(output_dir / f"{img_name}.png")
        saved += 1

    print(f"[seam] saved {saved} heatmaps to: {output_dir}")


def train_and_evaluate(cfg, device):
    train_loader, val_loader, eval_loader = build_dataloaders(cfg)
    model = SEAMNet(in_channels=cfg.in_channels, pretrained=cfg.pretrained).to(device)
    optimizer = Adam(model.parameters(), lr=cfg.lr)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "seam_best.pth"
    history_path = output_dir / "seam_history.csv"

    best_acc = -1.0
    history_rows = []

    for epoch in range(1, cfg.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, cfg)
        val_loss, val_acc = validate_classifier(model, val_loader, device, cfg)

        history_rows.append(
            {
                "epoch": epoch,
                **train_metrics,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        print(
            f"[seam] epoch {epoch:03d}/{cfg.epochs:03d} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"cls={train_metrics['cls_loss']:.4f} "
            f"er={train_metrics['er_loss']:.4f} "
            f"ecr={train_metrics['ecr_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

    pd.DataFrame(history_rows).to_csv(history_path, index=False, encoding="utf-8-sig")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    summary_path = output_dir / "seam_summary.csv"
    summary_df = evaluate_cam(model, eval_loader, device, cfg.label_dir, summary_path)
    return model, eval_loader, summary_df


def parse_args():
    parser = argparse.ArgumentParser(description="Train and validate a single-file SEAM baseline.")
    parser.add_argument("--train-list", default="E:/DWSLNet-main/voc12/train_mul_re.txt")
    parser.add_argument("--val-list", default="E:/DWSLNet-main/voc12/val_mul_re.txt")
    parser.add_argument("--eval-list", default="E:/DWSLNet-main/voc12/files2.txt")
    parser.add_argument("--label-dir", default="F:/val/label")
    parser.add_argument("--output-dir", default="seam_outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--in-channels", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambda-er", type=float, default=0.5)
    parser.add_argument("--lambda-ecr", type=float, default=0.2)
    parser.add_argument("--visual-dir", default="F:/val/new")
    parser.add_argument("--save-visualizations", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        in_channels=args.in_channels,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        train_list=args.train_list,
        val_list=args.val_list,
        eval_list=args.eval_list,
        label_dir=args.label_dir,
        output_dir=args.output_dir,
        lambda_er=args.lambda_er,
        lambda_ecr=args.lambda_ecr,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, eval_loader, summary_df = train_and_evaluate(cfg, device)

    if args.save_visualizations:
        save_cam_visualizations(model, eval_loader, device, args.visual_dir)

    print("\n=== Final Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved outputs to: {Path(cfg.output_dir).resolve()}")


if __name__ == "__main__":
    main()
