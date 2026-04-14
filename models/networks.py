import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.GELU()
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class ModernResidualBlock(nn.Module):
    """采用类似 ConvNeXt 思想与 GELU 激活的现代残差块，防止梯度消失"""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            # 深度可分离卷积，减少参数量同时提取丰富特征
            nn.Conv2d(in_c, in_c, 3, padding=1, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.Conv2d(in_c, out_c, 1, bias=False), # Pointwise
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c)
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c)
        ) if in_c != out_c else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))

class FeatureFusionModule(nn.Module):
    """时空特征融合模块：不仅计算绝对差异，还通过注意力机制提取变化敏感特征"""
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )

    def forward(self, x1, x2):
        diff = torch.abs(x1 - x2)
        # 拼接 T1, T2 和 差异特征
        concat_feat = torch.cat([x1, x2, diff], dim=1)
        fused = self.fusion_conv(concat_feat)
        # 施加双重注意力
        fused = fused * self.ca(fused)
        fused = fused * self.sa(fused)
        return fused

class SiamAttentionUNet(nn.Module):
    """融合双重注意力的现代孪生网络，目标准确度 > 85%"""
    def __init__(self, in_channels=3):
        super().__init__()
        # --- 编码器 ---
        self.enc1 = ModernResidualBlock(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ModernResidualBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ModernResidualBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ModernResidualBlock(256, 512)

        # --- 融合模块 ---
        self.fusion4 = FeatureFusionModule(512)
        self.fusion3 = FeatureFusionModule(256)
        self.fusion2 = FeatureFusionModule(128)
        self.fusion1 = FeatureFusionModule(64)

        # --- 解码器 ---
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = ModernResidualBlock(256 + 256, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ModernResidualBlock(128 + 128, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = ModernResidualBlock(64 + 64, 64)

        # 最终分类头 (带深度监督)
        self.final1 = nn.Conv2d(64, 1, kernel_size=1)
        self.final2 = nn.Conv2d(128, 1, kernel_size=1)
        self.final3 = nn.Conv2d(256, 1, kernel_size=1)

    def forward(self, x1, x2):
        # 1. 孪生特征提取
        e1_1, e1_2 = self.enc1(x1), self.enc1(x2)
        e2_1, e2_2 = self.enc2(self.pool1(e1_1)), self.enc2(self.pool1(e1_2))
        e3_1, e3_2 = self.enc3(self.pool2(e2_1)), self.enc3(self.pool2(e2_2))
        e4_1, e4_2 = self.enc4(self.pool3(e3_1)), self.enc4(self.pool3(e3_2))

        # 2. 时空特征融合
        f4 = self.fusion4(e4_1, e4_2)
        f3 = self.fusion3(e3_1, e3_2)
        f2 = self.fusion2(e2_1, e2_2)
        f1 = self.fusion1(e1_1, e1_2)

        # 3. 解码与特征级联
        d3 = self.dec3(torch.cat([self.up3(f4), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        # 4. 输出
        if self.training:
            return self.final1(d1), self.final2(d2), self.final3(d3)
        return self.final1(d1)