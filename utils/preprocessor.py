import cv2
import numpy as np
import torch
import torch.nn as nn


class ImagePreprocessor:
    @staticmethod
    def match_histograms_local(src, ref, block_size=128):
        """局部辐射归一化，避免季节变体造成的全局过拟合"""
        h, w, c = src.shape
        matched = np.zeros_like(src)

        for i in range(0, h, block_size):
            for j in range(0, w, block_size):
                src_block = src[i:i + block_size, j:j + block_size]
                ref_block = ref[i:i + block_size, j:j + block_size]
                if src_block.shape != ref_block.shape:
                    ref_block = cv2.resize(ref_block, (src_block.shape[1], src_block.shape[0]))

                matched_block = np.zeros_like(src_block)
                for ch in range(c):
                    s_c, r_c = src_block[:, :, ch], ref_block[:, :, ch]
                    s_hist, _ = np.histogram(s_c.flatten(), 256, [0, 256])
                    r_hist, _ = np.histogram(r_c.flatten(), 256, [0, 256])
                    s_cdf = s_hist.cumsum() / (s_hist.sum() + 1e-6)
                    r_cdf = r_hist.cumsum() / (r_hist.sum() + 1e-6)
                    map_val = np.interp(s_cdf, r_cdf, np.arange(256))
                    matched_block[:, :, ch] = map_val[s_c]
                matched[i:i + block_size, j:j + block_size] = matched_block

        return cv2.bilateralFilter(matched.astype(np.uint8), d=5, sigmaColor=30, sigmaSpace=30)

    @staticmethod
    def enhance_optical(img_np):
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)
        return cv2.bilateralFilter(enhanced, d=5, sigmaColor=50, sigmaSpace=50)


class DifferenceFeatureExtractor:
    @staticmethod
    def process(opt_t1, opt_t2):
        eps = 1e-6
        pool = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)
        diff_sq = torch.sum((pool(opt_t1) - pool(opt_t2)) ** 2, dim=1, keepdim=True)
        diff_mag = torch.sqrt(torch.sqrt(diff_sq + eps) + eps)

        def normalize(x):
            b, c, h, w = x.shape
            x_min = x.view(b, c, -1).min(dim=-1, keepdim=True)[0].unsqueeze(-1)
            x_max = x.view(b, c, -1).max(dim=-1, keepdim=True)[0].unsqueeze(-1)
            return (x - x_min) / (x_max - x_min + eps)

        return normalize(diff_mag)


class MaskPostProcessor:
    @staticmethod
    def clean_mask(mask_prob, threshold=0.5, min_area=50):
        mask_bin = (mask_prob > threshold).astype(np.uint8)
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros_like(mask_bin)
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                epsilon = 0.02 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                cv2.drawContours(clean_mask, [approx], -1, 1, thickness=cv2.FILLED)
        return clean_mask