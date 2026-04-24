import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels // 2 + skip_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)

        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = nn.functional.pad(
                x,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    Lightweight U-Net for binary segmentation with noisy pseudo labels.

    Args:
        in_channels: number of input image channels, e.g. 10 for multispectral input.
        num_classes: output channels. Use 1 for binary segmentation.
        base_channels: channel width of the first encoder stage.
        dropout: dropout rate used in deeper blocks to reduce overfitting.
    """

    def __init__(
        self,
        in_channels: int = 10,
        num_classes: int = 1,
        base_channels: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.inc = DoubleConv(in_channels, base_channels, dropout=0.0)
        self.down1 = Down(base_channels, base_channels * 2, dropout=0.0)
        self.down2 = Down(base_channels * 2, base_channels * 4, dropout=dropout)
        self.down3 = Down(base_channels * 4, base_channels * 8, dropout=dropout)
        self.down4 = Down(base_channels * 8, base_channels * 16, dropout=dropout)

        self.up1 = Up(base_channels * 16, base_channels * 8, base_channels * 8, dropout=dropout)
        self.up2 = Up(base_channels * 8, base_channels * 4, base_channels * 4, dropout=dropout)
        self.up3 = Up(base_channels * 4, base_channels * 2, base_channels * 2, dropout=0.0)
        self.up4 = Up(base_channels * 2, base_channels, base_channels, dropout=0.0)
        self.outc = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


if __name__ == "__main__":
    model = UNet(in_channels=10, num_classes=1, base_channels=32, dropout=0.1)
    x = torch.randn(2, 10, 256, 256)
    y = model(x)
    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
