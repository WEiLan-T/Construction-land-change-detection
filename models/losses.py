import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleRobustLoss(nn.Module):
    def __init__(self, pos_weight_val=8.0):
        super().__init__()
        # 使用固定的正样本权重应对类别不平衡
        self.pos_weight = torch.tensor([pos_weight_val])

    def forward(self, pred_logits, target):
        self.pos_weight = self.pos_weight.to(pred_logits.device)

        # 1. 加权 BCE
        bce_loss = F.binary_cross_entropy_with_logits(
            pred_logits,
            target,
            pos_weight=self.pos_weight
        )

        # 2. 基础 Dice Loss
        pred_probs = torch.sigmoid(pred_logits)
        smooth = 1.0
        intersection = (pred_probs * target).sum(dim=(2, 3))
        union = pred_probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice_loss = 1 - (2. * intersection + smooth) / (union + smooth)

        # 仅结合 BCE 和 Dice，不再引入复杂惩罚项
        return bce_loss + dice_loss.mean()