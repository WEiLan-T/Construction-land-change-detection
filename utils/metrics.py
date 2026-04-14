import os
import torch
import matplotlib.pyplot as plt


def calculate_metrics(pred_logits, target, threshold=0.5):
    """【科研级指标】同时计算 IoU, Precision, Recall, F1-Score"""
    pred_probs = torch.sigmoid(pred_logits)
    pred_mask = (pred_probs > threshold).float()

    tp = (pred_mask * target).sum(dim=(2, 3))
    fp = (pred_mask * (1 - target)).sum(dim=(2, 3))
    fn = ((1 - pred_mask) * target).sum(dim=(2, 3))

    iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    precision = (tp + 1e-6) / (tp + fp + 1e-6)
    recall = (tp + 1e-6) / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    return iou.mean().item(), precision.mean().item(), recall.mean().item(), f1.mean().item()


def plot_training_curves(train_losses, val_losses, val_ious, val_f1s, val_precs, val_recs, save_dir):
    """【科研级图表】生成 2x2 论文可用训练过程曲线"""
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(16, 10))

    # 1. Loss 曲线
    plt.subplot(2, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r--', label='Validation Loss', linewidth=2)
    plt.title('Convergence Analysis (Loss)', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs');
    plt.ylabel('Loss');
    plt.legend();
    plt.grid(True, linestyle=':', alpha=0.6)

    # 2. IoU & F1-Score 曲线 (核心指标)
    plt.subplot(2, 2, 2)
    plt.plot(epochs, val_ious, 'g-', label='Validation IoU', linewidth=2)
    plt.plot(epochs, val_f1s, 'm-', label='Validation F1-Score', linewidth=2)
    plt.title('Overall Accuracy (IoU & F1)', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs');
    plt.ylabel('Score');
    plt.legend();
    plt.grid(True, linestyle=':', alpha=0.6)

    # 3. Precision vs Recall 对抗曲线
    plt.subplot(2, 2, 3)
    plt.plot(epochs, val_precs, 'c-', label='Precision (精确率)', linewidth=2)
    plt.plot(epochs, val_recs, 'orange', label='Recall (召回率)', linewidth=2)
    plt.title('Precision-Recall Trade-off', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs');
    plt.ylabel('Score');
    plt.legend();
    plt.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_metrics_comprehensive.png"), dpi=300, bbox_inches='tight')
    plt.close()