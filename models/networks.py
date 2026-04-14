import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c)
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c)
        ) if in_c != out_c else nn.Sequential()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))


class SimpleResSiamUNet(nn.Module):
    """精简版变化检测网络，专注于基础特征差异提取，防过拟合"""

    def __init__(self, in_channels=3):
        super().__init__()
        # --- 共享权重的 Siamese 编码器 ---
        self.enc1 = ResidualBlock(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ResidualBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ResidualBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ResidualBlock(256, 512)

        # --- 解码器：逐层上采样并拼接特征差异 ---
        # 顶层特征融合 (Concat)
        self.up3 = nn.ConvTranspose2d(512 * 2, 256, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock(256 + 256, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock(128 + 128, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = ResidualBlock(64 + 64, 64)

        # 最终分类头
        self.final1 = nn.Conv2d(64, 1, kernel_size=1)
        self.final2 = nn.Conv2d(128, 1, kernel_size=1)
        self.final3 = nn.Conv2d(256, 1, kernel_size=1)

    def forward(self, x1, x2):
        # 1. 提取双分支特征
        e1_1, e1_2 = self.enc1(x1), self.enc1(x2)
        e2_1, e2_2 = self.enc2(self.pool1(e1_1)), self.enc2(self.pool1(e1_2))
        e3_1, e3_2 = self.enc3(self.pool2(e2_1)), self.enc3(self.pool2(e2_2))
        e4_1, e4_2 = self.enc4(self.pool3(e3_1)), self.enc4(self.pool3(e3_2))

        # 2. 最深层特征拼接
        diff4 = torch.cat([e4_1, e4_2], dim=1)

        # 3. 逐层解码并融入绝对差异 (Absolute Difference)
        # 强制网络学习“变化”区域的几何与语义信息
        d3 = self.dec3(torch.cat([self.up3(diff4), torch.abs(e3_1 - e3_2)], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), torch.abs(e2_1 - e2_2)], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), torch.abs(e1_1 - e1_2)], dim=1))

        # 4. 深层监督输出 (仅训练时返回多个尺度)
        if self.training:
            return self.final1(d1), self.final2(d2), self.final3(d3)
        return self.final1(d1)