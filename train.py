import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from tqdm import tqdm

from configs.config import SystemConfig
from data.dataset import RealDataset
# 修复：导入正确的类名
from models.networks import SimpleResSiamUNet
from models.losses import SimpleRobustLoss
from utils.metrics import calculate_metrics, plot_training_curves


def train_model():
    cfg = SystemConfig(modality='opt')
    cfg.print_status()

    BATCH_SIZE = 4
    ACCUMULATION_STEPS = 8
    EPOCHS = 100
    MAX_LR = 5e-4
    SAVE_DIR = "weights"

    # 提醒：如果你使用 SpaceNet 7，请务必修改此处的路径
    BASE_DATA_DIR = os.path.abspath(os.path.join(os.getcwd(), "dataset", "LEVIR-CD"))
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_dataset = RealDataset(os.path.join(BASE_DATA_DIR, "train"), cfg, mode='train')
    val_dataset = RealDataset(os.path.join(BASE_DATA_DIR, "val"), cfg, mode='val')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                              prefetch_factor=cfg.prefetch_factor)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                            prefetch_factor=cfg.prefetch_factor)

    # 修复：实例化正确的网络模型
    model = SimpleResSiamUNet(in_channels=cfg.get_in_channels()).to(cfg.device)

    pretrained_path = os.path.join(SAVE_DIR, "pretrained_encoder.pth")
    if os.path.exists(pretrained_path):
        model.load_state_dict(torch.load(pretrained_path), strict=False)
        print("✅ 成功加载差异感知自监督预训练编码器权重！")

    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999))

    # 修复：实例化正确的损失函数
    criterion = SimpleRobustLoss(pos_weight_val=8.0).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=1e-2)

    total_steps = (len(train_loader) // ACCUMULATION_STEPS + (
        1 if len(train_loader) % ACCUMULATION_STEPS != 0 else 0)) * EPOCHS

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, total_steps=total_steps
    )
    scaler = GradScaler()

    best_val_f1 = 0.0
    early_stop_patience = 15
    patience_counter = 0
    history = {'t_loss': [], 'v_loss': [], 'v_iou': [], 'v_f1': [], 'v_prec': [], 'v_rec': []}

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        pbar_train = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{EPOCHS}] Train")
        optimizer.zero_grad()

        for i, batch in enumerate(pbar_train):
            t1, t2, labels = batch['opt_t1'].to(cfg.device), batch['opt_t2'].to(cfg.device), batch['label'].to(
                cfg.device)

            # 深层监督标签，采用 nearest 保证插值后依然是 0/1 二值分布
            labels_d2 = F.interpolate(labels, scale_factor=0.5, mode='nearest')
            labels_d3 = F.interpolate(labels, scale_factor=0.25, mode='nearest')

            with autocast(device_type='cuda' if 'cuda' in cfg.device else 'cpu', dtype=torch.float16):
                # 训练模式下输出三个尺度
                preds1, preds2, preds3 = model(t1, t2)
                loss = (criterion(preds1, labels) +
                        0.5 * criterion(preds2, labels_d2) +
                        0.25 * criterion(preds3, labels_d3)) / ACCUMULATION_STEPS

            scaler.scale(loss).backward()
            train_loss += loss.item() * ACCUMULATION_STEPS

            if (i + 1) % ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

                ema_model.update_parameters(model)

                # BN 统计量零开销同步
                model_state = model.state_dict()
                ema_state = ema_model.module.state_dict()
                for key in model_state:
                    if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
                        ema_state[key].copy_(model_state[key])

        # --- 验证阶段 ---
        ema_model.eval()
        val_metrics = {'loss': 0.0, 'iou': 0.0, 'f1': 0.0, 'prec': 0.0, 'rec': 0.0}

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch [{epoch + 1}/{EPOCHS}] Val  "):
                t1, t2, labels = batch['opt_t1'].to(cfg.device), batch['opt_t2'].to(cfg.device), batch['label'].to(
                    cfg.device)
                with autocast(device_type='cuda' if 'cuda' in cfg.device else 'cpu', dtype=torch.float16):
                    # 评估模式下仅输出最终尺度
                    preds = ema_model(t1, t2)
                    v_loss = criterion(preds, labels)
                    iou, prec, rec, f1 = calculate_metrics(preds, labels)

                val_metrics['loss'] += v_loss.item()
                val_metrics['iou'] += iou
                val_metrics['prec'] += prec
                val_metrics['rec'] += rec
                val_metrics['f1'] += f1

        v_len = len(val_loader)
        avg_v_loss = val_metrics['loss'] / v_len
        avg_v_f1 = val_metrics['f1'] / v_len

        history['t_loss'].append(train_loss / len(train_loader))
        history['v_loss'].append(avg_v_loss)
        history['v_iou'].append(val_metrics['iou'] / v_len)
        history['v_f1'].append(avg_v_f1)
        history['v_prec'].append(val_metrics['prec'] / v_len)
        history['v_rec'].append(val_metrics['rec'] / v_len)

        print(
            f"📊 Val Loss: {avg_v_loss:.4f} | Val F1: {avg_v_f1:.4f} | Prec: {val_metrics['prec'] / v_len:.4f} | Rec: {val_metrics['rec'] / v_len:.4f}")

        if avg_v_f1 > best_val_f1:
            best_val_f1 = avg_v_f1
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))
            torch.save(ema_model.module.state_dict(), os.path.join(SAVE_DIR, "best_model_ema.pth"))
            print(f"🥇 F1-Score 创下新纪录({avg_v_f1:.4f})！模型已保存。")
        else:
            patience_counter += 1
            print(f"⚠️ 验证集 F1 未提升，耐心值: {patience_counter}/{early_stop_patience}")
            if patience_counter >= early_stop_patience:
                break

    plot_training_curves(history['t_loss'], history['v_loss'], history['v_iou'],
                         history['v_f1'], history['v_prec'], history['v_rec'], SAVE_DIR)


if __name__ == "__main__":
    train_model()