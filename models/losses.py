import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridFocalDiceLoss(nn.Module):
    """结合 Focal Loss 与 Dice Loss，专门对抗类别不平衡与困难样本"""

    def __init__(self, alpha=0.25, gamma=2.0, pos_weight_val=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = torch.tensor([pos_weight_val])

    def forward(self, pred_logits, target):
        self.pos_weight = self.pos_weight.to(pred_logits.device)

        # 1. Focal Loss (处理困难边界与类别不平衡)
        bce_loss = F.binary_cross_entropy_with_logits(pred_logits, target, reduction='none', pos_weight=self.pos_weight)
        pred_probs = torch.sigmoid(pred_logits)
        p_t = pred_probs * target + (1 - pred_probs) * (1 - target)
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * bce_loss
        focal_loss = focal_loss.mean()

        # 2. Dice Loss (优化全局 IoU 表现)
        smooth = 1.0
        intersection = (pred_probs * target).sum(dim=(2, 3))
        union = pred_probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice_loss = 1 - (2. * intersection + smooth) / (union + smooth)

        return focal_loss + dice_loss.mean()