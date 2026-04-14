import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A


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

        # 引入 Albumentations 强数据增强 (针对多时相图像的联合增强)
        if self.mode == 'train':
            self.spatial_transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.2, rotate_limit=45, p=0.5)
            ], additional_targets={'image0': 'image'})

            self.color_transform = A.Compose([
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.7),
                A.RandomBrightnessContrast(p=0.5)
            ])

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

            # 裁剪或填充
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

            # 数据增强
            if self.mode == 'train':
                # 联合空间变换
                augmented = self.spatial_transform(image=img_A, image0=img_B, mask=label)
                img_A, img_B, label = augmented['image'], augmented['image0'], augmented['mask']
                # 独立色彩变换 (模拟不同时间的光照差异)
                img_A = self.color_transform(image=img_A)['image']
                img_B = self.color_transform(image=img_B)['image']

            if self.mode != 'train' or np.sum(label) > 10:
                break
            idx = np.random.randint(0, len(self.image_files))

        img_A = torch.from_numpy(img_A.transpose(2, 0, 1)).float() / 255.0
        img_B = torch.from_numpy(img_B.transpose(2, 0, 1)).float() / 255.0
        label = torch.from_numpy(label).unsqueeze(0).float()

        return {'opt_t1': img_A, 'opt_t2': img_B, 'label': label}