import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):
    """3D Convolutional Block: Conv -> BatchNorm -> ReLU"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DoubleConv3D(nn.Module):
    """Double 3D Convolutional Block"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            ConvBlock3D(in_channels, out_channels),
            ConvBlock3D(out_channels, out_channels)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down3D(nn.Module):
    """Downsampling block: MaxPool -> DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool3d(2),
            DoubleConv3D(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up3D(nn.Module):
    """Upsampling block: Transpose Conv -> DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv3D(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)

        # Handle size mismatch due to convolutions
        diff_d = skip.size(2) - x.size(2)
        diff_h = skip.size(3) - x.size(3)
        diff_w = skip.size(4) - x.size(4)

        x = F.pad(x, (diff_w // 2, diff_w - diff_w // 2,
                      diff_h // 2, diff_h - diff_h // 2,
                      diff_d // 2, diff_d - diff_d // 2))

        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x


class UNet3D(nn.Module):
    """3D U-Net for volumetric medical image segmentation"""
    def __init__(self, in_channels=2, out_channels=4, features=64):
        """
        Args:
            in_channels: Number of input channels (modalities)
            out_channels: Number of output channels (segmentation classes)
            features: Number of base features
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features

        # Encoder (contracting path)
        self.input_conv = DoubleConv3D(in_channels, features)
        self.down1 = Down3D(features, features * 2)
        self.down2 = Down3D(features * 2, features * 4)
        self.down3 = Down3D(features * 4, features * 8)

        # Bottleneck
        self.bottleneck = DoubleConv3D(features * 8, features * 16)

        # Decoder (expanding path)
        self.up3 = Up3D(features * 16, features * 8)
        self.up2 = Up3D(features * 8, features * 4)
        self.up1 = Up3D(features * 4, features * 2)

        # Final output
        self.final_conv = nn.Sequential(
            DoubleConv3D(features * 2, features),
            nn.Conv3d(features, out_channels, kernel_size=1)
        )

    def forward(self, x):
        # Encoder
        enc1 = self.input_conv(x)
        enc2 = self.down1(enc1)
        enc3 = self.down2(enc2)
        enc4 = self.down3(enc3)

        # Bottleneck
        bottleneck = self.bottleneck(enc4)

        # Decoder
        dec4 = self.up3(bottleneck, enc4)
        dec3 = self.up2(dec4, enc3)
        dec2 = self.up1(dec3, enc2)

        # Output
        out = self.final_conv(torch.cat([dec2, enc1], dim=1))
        return out


if __name__ == "__main__":
    # Test model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet3D(in_channels=2, out_channels=4, features=32).to(device)

    # Dummy input
    x = torch.randn(1, 2, 64, 64, 64).to(device)
    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model loaded on device: {device}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
