import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.amp import autocast, GradScaler

from configs.config import SystemConfig
from data.dataset import RealDataset
# 🚨 修复：导入我们全新升级的注意力网络架构和现代残差块
from models.networks import SiamAttentionUNet, ModernResidualBlock


class PretrainDiffModel(nn.Module):
    """
    预训练差异感知重建模型
    基于最新的 SiamAttentionUNet 编码器，让模型提前学习如何提取“光照/季节无关的纯物理差异”
    """

    def __init__(self, in_channels=3):
        super().__init__()
        # 实例化最新的高级网络
        base_model = SiamAttentionUNet(in_channels=in_channels)

        # 共享高级网络的编码器部分
        self.enc1 = base_model.enc1
        self.pool1 = base_model.pool1
        self.enc2 = base_model.enc2
        self.pool2 = base_model.pool2
        self.enc3 = base_model.enc3
        self.pool3 = base_model.pool3
        self.enc4 = base_model.enc4

        # 预训练专用的简易解码器 (采用最新的 ModernResidualBlock 防止梯度消失)
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = ModernResidualBlock(256 + 256, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ModernResidualBlock(128 + 128, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = ModernResidualBlock(64 + 64, 64)

        self.final_recon = nn.Conv2d(64, in_channels, kernel_size=1)

    def forward(self, x1, x2):
        # 孪生特征提取
        e1_1, e1_2 = self.enc1(x1), self.enc1(x2)
        e2_1, e2_2 = self.enc2(self.pool1(e1_1)), self.enc2(self.pool1(e1_2))
        e3_1, e3_2 = self.enc3(self.pool2(e2_1)), self.enc3(self.pool2(e2_2))
        e4_1, e4_2 = self.enc4(self.pool3(e3_1)), self.enc4(self.pool3(e3_2))

        # 计算不同尺度的绝对差异
        diff4 = torch.abs(e4_1 - e4_2)
        diff3 = torch.abs(e3_1 - e3_2)
        diff2 = torch.abs(e2_1 - e2_2)
        diff1 = torch.abs(e1_1 - e1_2)

        # 逐层解码恢复成原图尺寸的差异热力图
        d3 = self.dec3(torch.cat([self.up3(diff4), diff3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), diff2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), diff1], dim=1))

        return self.final_recon(d1)


def pretrain():
    cfg = SystemConfig(modality='opt')
    cfg.print_status()

    # 💡 针对 RTX 5070 的本地满血配置
    BATCH_SIZE = 6  # 预训练因为不涉及复杂的注意力融合模块，Batch Size 可以开到 8 或 16
    EPOCHS = 30
    LR = 1e-4
    SAVE_DIR = "weights"
    os.makedirs(SAVE_DIR, exist_ok=True)

    BASE_DATA_DIR = os.path.abspath(os.path.join(os.getcwd(), "dataset", "LEVIR-CD"))

    train_dataset = RealDataset(os.path.join(BASE_DATA_DIR, "train"), cfg, mode='train')
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory
    )

    model = PretrainDiffModel(in_channels=cfg.get_in_channels()).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scaler = GradScaler()

    print("🚀 开始执行差异感知预训练 (Difference-Aware Pre-training)...")
    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Pretrain Epoch [{epoch + 1}/{EPOCHS}]")

        for batch in pbar:
            t1 = batch['opt_t1'].to(cfg.device)
            t2 = batch['opt_t2'].to(cfg.device)

            # 目标就是让模型重构出这两张图的纯像素差异
            target_diff = torch.abs(t1 - t2)

            optimizer.zero_grad()

            with autocast(device_type='cuda' if 'cuda' in cfg.device else 'cpu', dtype=torch.float16):
                pred_diff = model(t1, t2)
                loss = criterion(pred_diff, target_diff)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix({'MSE Loss': f"{loss.item():.4f}"})

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch [{epoch + 1}/{EPOCHS}] | Avg MSE Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            # 只提取编码器的权重，保存给下游真正的检测任务用
            encoder_state = {
                'enc1': model.enc1.state_dict(),
                'enc2': model.enc2.state_dict(),
                'enc3': model.enc3.state_dict(),
                'enc4': model.enc4.state_dict(),
            }
            downstream_state = {}
            for enc_name, state in encoder_state.items():
                for key, val in state.items():
                    downstream_state[f'{enc_name}.{key}'] = val

            torch.save(downstream_state, os.path.join(SAVE_DIR, "pretrained_encoder.pth"))
            print(f"  -> 差异重建误差下降，已保存最优编码器预训练权重。")


if __name__ == "__main__":
    pretrain()