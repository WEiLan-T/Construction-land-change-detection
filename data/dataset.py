import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


class RealDataset(Dataset):
    def __init__(self, data_dir, cfg, mode='train', target_size=512):
        self.cfg = cfg
        self.mode = mode
        self.target_size = target_size
        self.dir_A = os.path.join(data_dir, 'A')
        self.dir_B = os.path.join(data_dir, 'B')
        self.dir_label = os.path.join(data_dir, 'label')

        if not os.path.exists(self.dir_A):
            raise FileNotFoundError(f"找不到数据目录: {self.dir_A}")
        self.image_files = [f for f in os.listdir(self.dir_A) if f.endswith(('.png', '.jpg', '.tif'))]

    def _safe_read_image(self, path):
        if not os.path.exists(path): raise FileNotFoundError(f"找不到文件: {path}")
        img_data = np.fromfile(path, dtype=np.uint8)
        img_bgr = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    def _safe_read_gray(self, path):
        if not os.path.exists(path): return None
        img_data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(img_data, cv2.IMREAD_GRAYSCALE)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # 强制正样本采样逻辑 (仅训练时)
        max_attempts = 10
        for _ in range(max_attempts):
            name = self.image_files[idx]
            img_A = self._safe_read_image(os.path.join(self.dir_A, name))
            img_B = self._safe_read_image(os.path.join(self.dir_B, name))

            label_path = os.path.join(self.dir_label, name)
            label = self._safe_read_gray(label_path) if os.path.exists(label_path) else None
            label = (label > 127).astype(np.float32) if label is not None else np.zeros(img_A.shape[:2],
                                                                                        dtype=np.float32)

            h, w = img_A.shape[:2]
            crop_size = self.target_size

            # 统一裁剪逻辑
            if h > crop_size or w > crop_size:
                top = np.random.randint(0, max(1, h - crop_size + 1))
                left = np.random.randint(0, max(1, w - crop_size + 1))
                img_A = img_A[top:top + crop_size, left:left + crop_size]
                img_B = img_B[top:top + crop_size, left:left + crop_size]
                label = label[top:top + crop_size, left:left + crop_size]
            elif h < crop_size or w < crop_size:
                pad_h = max(0, crop_size - h)
                pad_w = max(0, crop_size - w)
                img_A = cv2.copyMakeBorder(img_A, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
                img_B = cv2.copyMakeBorder(img_B, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
                label = cv2.copyMakeBorder(label, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

            # 校验是否包含变化像素 (仅在训练模式下强制采样)
            # 如果包含变化，或者尝试次数用尽，则跳出循环
            if self.mode != 'train' or np.sum(label) > 10:
                break

            # 如果是全背景切片，随机换一张图重新尝试
            idx = np.random.randint(0, len(self.image_files))

        # 转换为 Tensor
        img_A = torch.from_numpy(img_A.transpose(2, 0, 1)).float() / 255.0
        img_B = torch.from_numpy(img_B.transpose(2, 0, 1)).float() / 255.0
        label = torch.from_numpy(label).unsqueeze(0).float()

        return {'opt_t1': img_A, 'opt_t2': img_B, 'label': label}