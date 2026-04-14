import sys
import os

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import random
import glob
import datetime
import numpy as np
import cv2
import torch
import torch.nn.functional as F

import tkinter as tk
from tkinter import filedialog, messagebox
from tkinterdnd2 import TkinterDnD, DND_FILES
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from configs.config import SystemConfig
# 引入最新的强化版架构
from models.networks import SiamAttentionUNet
from utils.preprocessor import ImagePreprocessor, DifferenceFeatureExtractor, MaskPostProcessor

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except:
    pass

class CDSystemGUI(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title("多源遥感智能变化检测平台 v9.0 (混合注意力架构)")
        self.geometry("1600x950")
        self.configure(bg="#e8ebf0")

        self.cfg = SystemConfig(modality='opt')

        # 实例化最新的高精度网络模型
        self.model = SiamAttentionUNet(in_channels=self.cfg.get_in_channels()).to(self.cfg.device)
        self.load_model_weights()

        self.curr_t1_path = self.curr_t2_path = None
        self.results_dir = os.path.join(os.getcwd(), "results")
        os.makedirs(self.results_dir, exist_ok=True)

        self._setup_ui()

    def load_model_weights(self):
        weight_paths = ["weights/best_model_ema.pth", "weights/best_model.pth"]
        loaded = False

        for weight_path in weight_paths:
            if os.path.exists(weight_path):
                try:
                    self.model.load_state_dict(torch.load(weight_path, map_location=self.cfg.device), strict=False)
                    print(f"✅ 成功加载高精度权重: {weight_path}")
                    loaded = True
                    break
                except Exception as e:
                    print(f"⚠️ 读取 {weight_path} 异常: {e}")

        if not loaded:
            print("⚠️ 警告：当前未找到训练好的权重文件。平台已处于就绪状态，预测结果将是随机的。")

        self.model.eval()

    def _safe_read_image(self, path):
        if not path or not os.path.exists(path): return None
        img_data = np.fromfile(path, dtype=np.uint8)
        img_bgr = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        if img_bgr is None: return None
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    def _safe_save_image(self, save_path, img_array, is_rgb=True):
        if is_rgb and len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        cv2.imencode('.png', img_array)[1].tofile(save_path)

    def _setup_ui(self):
        left_panel = tk.Frame(self, bg="#2c3e50", width=320)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)
        left_panel.pack_propagate(False)

        tk.Label(left_panel, text="变化检测引擎控制台", bg="#2c3e50", fg="white", font=("Microsoft YaHei", 16, "bold")).pack(pady=15)

        frame_drag = tk.LabelFrame(left_panel, text="模块 A: 图像载入", bg="#2c3e50", fg="#f39c12", font=("Arial", 11, "bold"))
        frame_drag.pack(fill=tk.X, padx=10, pady=5)
        self.lbl_t1 = tk.Label(frame_drag, text="[基准期 T1]\n拖拽图像至此", bg="#34495e", fg="white", height=3, relief=tk.SOLID)
        self.lbl_t1.pack(fill=tk.X, padx=10, pady=5)
        self.lbl_t1.drop_target_register(DND_FILES)
        self.lbl_t1.dnd_bind('<<Drop>>', lambda e: self.on_drop(e, 't1'))

        self.lbl_t2 = tk.Label(frame_drag, text="[复测期 T2]\n拖拽图像至此", bg="#34495e", fg="white", height=3, relief=tk.SOLID)
        self.lbl_t2.pack(fill=tk.X, padx=10, pady=5)
        self.lbl_t2.drop_target_register(DND_FILES)
        self.lbl_t2.dnd_bind('<<Drop>>', lambda e: self.on_drop(e, 't2'))

        frame_algo = tk.LabelFrame(left_panel, text="模块 B: 算法策略", bg="#2c3e50", fg="#ecf0f1", font=("Arial", 11, "bold"))
        frame_algo.pack(fill=tk.X, padx=10, pady=10)

        self.var_pre = tk.BooleanVar(value=True)
        tk.Checkbutton(frame_algo, text="启用直方图辐射归一化", variable=self.var_pre, bg="#2c3e50", fg="white", selectcolor="#34495e").pack(anchor=tk.W, padx=5, pady=2)
        self.var_post = tk.BooleanVar(value=True)
        tk.Checkbutton(frame_algo, text="启用形态学与噪点清洗", variable=self.var_post, bg="#2c3e50", fg="white", selectcolor="#34495e").pack(anchor=tk.W, padx=5, pady=2)

        tk.Button(frame_algo, text="🚀 启动变化检测", command=self.run_pipeline, bg="#e74c3c", fg="white", font=("Arial", 12, "bold"), height=2).pack(fill=tk.X, padx=10, pady=15)
        tk.Button(frame_algo, text="📁 查看分析报告", command=lambda: os.startfile(self.results_dir), bg="#95a5a6", fg="white").pack(fill=tk.X, padx=10, pady=5)

        self.status_var = tk.StringVar(value="系统就绪，等待录入...")
        tk.Label(left_panel, textvariable=self.status_var, bg="#2c3e50", fg="#f1c40f", wraplength=300).pack(side=tk.BOTTOM, pady=20)

        right_panel = tk.Frame(self, bg="white")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig, self.axs = plt.subplots(2, 2, figsize=(10, 8))
        plt.subplots_adjust(wspace=0.1, hspace=0.2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        self.reset_plot()

    def reset_plot(self):
        titles = [["基准期 (T1)", "复测期 (T2)"], ["差异物理先验 (辅助参考)", "AI 提取的变化图斑"]]
        for i in range(2):
            for j in range(2):
                self.axs[i, j].clear()
                self.axs[i, j].set_title(titles[i][j], fontsize=12, fontweight='bold')
                self.axs[i, j].axis('off')
        self.canvas.draw()

    def on_drop(self, event, target):
        path = event.data.strip('{}')
        if target == 't1':
            self.curr_t1_path = path
            self.lbl_t1.config(text=f"[T1]\n{os.path.basename(path)}", bg="#27ae60")
        else:
            self.curr_t2_path = path
            self.lbl_t2.config(text=f"[T2]\n{os.path.basename(path)}", bg="#27ae60")
        self.preview()

    def preview(self):
        self.reset_plot()
        img1 = self._safe_read_image(self.curr_t1_path)
        img2 = self._safe_read_image(self.curr_t2_path)
        if img1 is not None: self.axs[0, 0].imshow(img1)
        if img2 is not None: self.axs[0, 1].imshow(img2)
        self.canvas.draw()

    def run_pipeline(self):
        if not self.curr_t1_path or not self.curr_t2_path:
            messagebox.showwarning("提示", "请完整加载 T1 和 T2 图像")
            return

        self.status_var.set("🚀 SiamAttention 引擎推理中...")
        self.update()

        img1_np = self._safe_read_image(self.curr_t1_path)
        img2_np = self._safe_read_image(self.curr_t2_path)

        if self.var_pre.get():
            opt_t2 = ImagePreprocessor.match_histograms_local(img2_np.copy(), img1_np.copy())
            opt_t1 = img1_np.copy()
        else:
            opt_t1, opt_t2 = img1_np.copy(), img2_np.copy()

        t1_t = torch.tensor(opt_t1.transpose(2, 0, 1) / 255.0).float().unsqueeze(0).to(self.cfg.device)
        t2_t = torch.tensor(opt_t2.transpose(2, 0, 1) / 255.0).float().unsqueeze(0).to(self.cfg.device)
        prior_vis = DifferenceFeatureExtractor.process(t1_t, t2_t).squeeze().cpu().numpy()

        h, w = img1_np.shape[:2]
        ps, stride = self.cfg.img_size, self.cfg.img_size // 2
        pad_h, pad_w = (ps - (h % ps)) % ps, (ps - (w % ps)) % ps
        t1_pad = F.pad(t1_t, (0, pad_w, 0, pad_h), mode='reflect') if pad_h > 0 or pad_w > 0 else t1_t
        t2_pad = F.pad(t2_t, (0, pad_w, 0, pad_h), mode='reflect') if pad_h > 0 or pad_w > 0 else t2_t

        pred_mask = torch.zeros((1, 1, t1_pad.shape[2], t1_pad.shape[3]), device=self.cfg.device)
        count_map = torch.zeros((1, 1, t1_pad.shape[2], t1_pad.shape[3]), device=self.cfg.device)

        with torch.amp.autocast(device_type='cuda' if 'cuda' in self.cfg.device else 'cpu'):
            with torch.no_grad():
                for y in range(0, t1_pad.shape[2] - ps + 1, stride):
                    for x in range(0, t1_pad.shape[3] - ps + 1, stride):
                        p1 = t1_pad[:, :, y:y+ps, x:x+ps]
                        p2 = t2_pad[:, :, y:y+ps, x:x+ps]

                        # TTA 策略：提升边界细腻度
                        p_orig = torch.sigmoid(self.model(p1, p2))
                        p_rot = torch.rot90(torch.sigmoid(self.model(torch.rot90(p1, k=2, dims=[2,3]), torch.rot90(p2, k=2, dims=[2,3]))), k=-2, dims=[2,3])
                        ensemble_p = (p_orig * 0.7) + (p_rot * 0.3)

                        pred_mask[:, :, y:y+ps, x:x+ps] += ensemble_p
                        count_map[:, :, y:y+ps, x:x+ps] += 1

        pred_prob = (pred_mask / count_map)[:, :, :h, :w].squeeze().cpu().numpy()
        dynamic_thresh = 0.5
        if pred_prob.max() < 0.5 and pred_prob.max() > 0.1:
            dynamic_thresh = pred_prob.max() * 0.6

        if self.var_post.get():
            final_mask = MaskPostProcessor.clean_mask(pred_prob, threshold=dynamic_thresh)
        else:
            final_mask = (pred_prob > dynamic_thresh).astype(np.uint8)

        self.axs[1, 0].imshow(prior_vis, cmap='jet')
        self.axs[1, 1].imshow(final_mask, cmap='gray')
        self.canvas.draw()
        self.save_all_results(img1_np, img2_np, prior_vis, final_mask)

    def save_all_results(self, t1, t2, prior, mask):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(self.results_dir, f"Analysis_{timestamp}")
        os.makedirs(save_dir, exist_ok=True)
        self._safe_save_image(os.path.join(save_dir, "1_T1.png"), t1)
        self._safe_save_image(os.path.join(save_dir, "2_T2.png"), t2)
        self._safe_save_image(os.path.join(save_dir, "3_Prior.png"), cv2.applyColorMap((prior * 255).astype(np.uint8), cv2.COLORMAP_JET), is_rgb=False)
        self._safe_save_image(os.path.join(save_dir, "4_ChangeMask.png"), (mask * 255).astype(np.uint8), is_rgb=False)
        self.status_var.set(f"✅ 分析完成！报告已存至 results 目录")

if __name__ == "__main__":
    app = CDSystemGUI()
    app.mainloop()