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
# 修复：导入新的核心基础模型
from models.networks import SimpleResSiamUNet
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
        self.title("多源遥感智能变化检测平台 v8.0")
        self.geometry("1600x950")
        self.configure(bg="#e8ebf0")

        self.cfg = SystemConfig(modality='opt')

        # 修复：实例化正确的网络模型
        self.model = SimpleResSiamUNet(in_channels=self.cfg.get_in_channels()).to(self.cfg.device)
        self.load_model_weights()

        self.curr_t1_path = self.curr_t2_path = None
        self.results_dir = os.path.join(os.getcwd(), "results")
        os.makedirs(self.results_dir, exist_ok=True)

        self._setup_ui()

    def load_model_weights(self):
        # 优先加载带有 EMA 平滑的最新权重，如果没有则找普通权重
        weight_paths = ["weights/best_model_ema.pth", "weights/best_model.pth", "weights/pretrained_encoder.pth"]
        loaded = False

        for weight_path in weight_paths:
            if os.path.exists(weight_path):
                try:
                    # strict=False 允许加载结构不完全匹配的权重（忽略新增/删除的层）
                    self.model.load_state_dict(torch.load(weight_path, map_location=self.cfg.device), strict=False)
                    print(f"✅ 成功加载权重: {weight_path} (由于架构可能升级，已启用非严格模式)")
                    loaded = True
                    break
                except Exception as e:
                    print(f"⚠️ 读取 {weight_path} 时遇到异常: {e}")

        if not loaded:
            print("⚠️ 找不到任何权重文件！当前模型使用随机初始化权重，预测结果将是混乱的。请先运行 train.py")

        self.model.eval()

    # 🛡️ 安全读取带有中文字符的图片路径
    def _safe_read_image(self, path):
        if not path or not os.path.exists(path): return None
        img_data = np.fromfile(path, dtype=np.uint8)
        img_bgr = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        if img_bgr is None: return None
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 🛡️ 安全保存带有中文字符的图片路径
    def _safe_save_image(self, save_path, img_array, is_rgb=True):
        if is_rgb and len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        cv2.imencode('.png', img_array)[1].tofile(save_path)

    def _setup_ui(self):
        # ========== 左侧控制面板 ==========
        left_panel = tk.Frame(self, bg="#2c3e50", width=320)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)
        left_panel.pack_propagate(False)

        tk.Label(left_panel, text="数据加载与控制", bg="#2c3e50", fg="white",
                 font=("Microsoft YaHei", 16, "bold")).pack(pady=15)

        # 模块 A: 拖拽载入
        frame_drag = tk.LabelFrame(left_panel, text="模块 A: 拖拽载入", bg="#2c3e50", fg="#f39c12",
                                   font=("Arial", 11, "bold"))
        frame_drag.pack(fill=tk.X, padx=10, pady=5)

        self.lbl_t1 = tk.Label(frame_drag, text="[T1 时相]\n拖拽至此", bg="#34495e", fg="white", height=3,
                               relief=tk.SOLID)
        self.lbl_t1.pack(fill=tk.X, padx=10, pady=5)
        self.lbl_t1.drop_target_register(DND_FILES)
        self.lbl_t1.dnd_bind('<<Drop>>', lambda e: self.on_drop(e, 't1'))

        self.lbl_t2 = tk.Label(frame_drag, text="[T2 时相]\n拖拽至此", bg="#34495e", fg="white", height=3,
                               relief=tk.SOLID)
        self.lbl_t2.pack(fill=tk.X, padx=10, pady=5)
        self.lbl_t2.drop_target_register(DND_FILES)
        self.lbl_t2.dnd_bind('<<Drop>>', lambda e: self.on_drop(e, 't2'))

        # 模块 B: 数据集抽样
        frame_batch = tk.LabelFrame(left_panel, text="模块 B: 数据集抽样", bg="#2c3e50", fg="#3498db",
                                    font=("Arial", 11, "bold"))
        frame_batch.pack(fill=tk.X, padx=10, pady=10)
        tk.Button(frame_batch, text="📂 挂载测试集目录", command=self.load_dataset, bg="#2980b9", fg="white").pack(
            fill=tk.X, padx=10, pady=5)
        self.btn_next = tk.Button(frame_batch, text="▶ 随机抽取图像", command=self.next_sample, state=tk.DISABLED,
                                  bg="#27ae60", fg="white")
        self.btn_next.pack(fill=tk.X, padx=10, pady=5)

        # 模块 C: 核心引擎设置
        frame_algo = tk.LabelFrame(left_panel, text="核心引擎设置", bg="#2c3e50", fg="#ecf0f1",
                                   font=("Arial", 11, "bold"))
        frame_algo.pack(fill=tk.X, padx=10, pady=10)

        self.var_pre = tk.BooleanVar(value=False)
        tk.Checkbutton(frame_algo, text="启用局部辐射归一化与增强", variable=self.var_pre, bg="#2c3e50", fg="white",
                       selectcolor="#34495e").pack(anchor=tk.W, padx=5, pady=2)

        self.var_post = tk.BooleanVar(value=True)
        tk.Checkbutton(frame_algo, text="启用多边形拟合后处理", variable=self.var_post, bg="#2c3e50", fg="white",
                       selectcolor="#34495e").pack(anchor=tk.W, padx=5, pady=2)

        tk.Button(frame_algo, text="🚀 运行检测并导出报告", command=self.run_pipeline, bg="#e74c3c", fg="white",
                  font=("Arial", 12, "bold"), height=2).pack(fill=tk.X, padx=10, pady=10)
        tk.Button(frame_algo, text="📁 打开结果目录", command=lambda: os.startfile(self.results_dir), bg="#95a5a6",
                  fg="white").pack(fill=tk.X, padx=10, pady=5)

        self.status_var = tk.StringVar(value="就绪: 等待数据录入...")
        tk.Label(left_panel, textvariable=self.status_var, bg="#2c3e50", fg="#f1c40f", wraplength=300).pack(
            side=tk.BOTTOM, pady=20)

        # ========== 右侧绘图面板 ==========
        right_panel = tk.Frame(self, bg="white")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig, self.axs = plt.subplots(2, 2, figsize=(10, 8))
        plt.subplots_adjust(wspace=0.1, hspace=0.2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        self.reset_plot()

    def reset_plot(self):
        titles = [["T1 时相", "T2 时相"], ["物理先验图 (基准)", "Res-Siam-UNet 检测结果"]]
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

    def load_dataset(self):
        folder_path = filedialog.askdirectory(title="选择包含 A 和 B 文件夹的测试集根目录")
        if not folder_path: return

        self.dir_A = os.path.join(folder_path, 'A')
        self.dir_B = os.path.join(folder_path, 'B')

        if not os.path.exists(self.dir_A) or not os.path.exists(self.dir_B):
            messagebox.showerror("错误", f"找不到标准目录 A 或 B\n路径: {folder_path}")
            return

        self.dataset_files = glob.glob(os.path.join(self.dir_A, '*.*'))
        if self.dataset_files:
            self.btn_next.config(state=tk.NORMAL)
            self.next_sample()
            self.status_var.set(f"✅ 成功挂载 {len(self.dataset_files)} 张测试图")

    def next_sample(self):
        self.curr_t1_path = random.choice(self.dataset_files)
        filename = os.path.basename(self.curr_t1_path)
        self.curr_t2_path = os.path.join(self.dir_B, filename)

        self.lbl_t1.config(text=f"[T1]\n{filename}", bg="#34495e")
        self.lbl_t2.config(text=f"[T2]\n{filename}", bg="#34495e")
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
            messagebox.showwarning("提示", "请先载入 T1 和 T2 图像！")
            return

        self.status_var.set("🚀 模型重叠滑窗推理与特征对齐中...")
        self.update()

        img1_np = self._safe_read_image(self.curr_t1_path)
        img2_np = self._safe_read_image(self.curr_t2_path)

        if img1_np is None or img2_np is None:
            messagebox.showerror("读取失败", "无法解码图像，可能文件损坏或路径异常！")
            return

        h, w = img1_np.shape[:2]
        opt_t1, opt_t2 = img1_np.copy(), img2_np.copy()

        # 🌟 应用优化的局部辐射归一化与增强
        if self.var_pre.get():
            opt_t2 = ImagePreprocessor.match_histograms_local(opt_t2, opt_t1)
            opt_t1 = ImagePreprocessor.enhance_optical(opt_t1)
            opt_t2 = ImagePreprocessor.enhance_optical(opt_t2)

        t1_t = torch.tensor(opt_t1.transpose(2, 0, 1) / 255.0).float().unsqueeze(0).to(self.cfg.device)
        t2_t = torch.tensor(opt_t2.transpose(2, 0, 1) / 255.0).float().unsqueeze(0).to(self.cfg.device)

        # 物理先验差异提取
        prior_vis = DifferenceFeatureExtractor.process(t1_t, t2_t).squeeze().cpu().numpy()

        # 🌟 恢复大图重叠滑窗推理 (Sliding Window Inference)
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
                        p1 = t1_pad[:, :, y:y + ps, x:x + ps]
                        p2 = t2_pad[:, :, y:y + ps, x:x + ps]

                        # 1. 原图推理 (基准)
                        p_orig = torch.sigmoid(self.model(p1, p2))

                        # 👇 ------ 🟢 优化后的安全 TTA 策略 🟢 ------ 👇
                        # 策略 A: 旋转 180 度 (中心对称，比单轴翻转对可形变卷积更友好)
                        p1_rot = torch.rot90(p1, k=2, dims=[2, 3])
                        p2_rot = torch.rot90(p2, k=2, dims=[2, 3])
                        p_rot = torch.rot90(torch.sigmoid(self.model(p1_rot, p2_rot)), k=-2, dims=[2, 3])

                        # 策略 B: 颜色抖动 TTA (不改变空间结构，专门针对不同时间的光照差异)
                        # 给 T1 和 T2 加上极其微小的亮度/对比度扰动，不影响空间特征
                        p1_bright = torch.clamp(p1 * 1.05, 0.0, 1.0)
                        p2_bright = torch.clamp(p2 * 1.05, 0.0, 1.0)
                        p_bright = torch.sigmoid(self.model(p1_bright, p2_bright))

                        # 融合三者结果 (权重可以按需微调，原图权重大一些更稳)
                        # 防止极端情况下产生异常值，做了 clamp
                        ensemble_p = (p_orig * 0.5) + (p_rot * 0.25) + (p_bright * 0.25)
                        ensemble_p = torch.clamp(ensemble_p, 0.0, 1.0)
                        # 👆 ------------------------------------------ 👆

                        pred_mask[:, :, y:y + ps, x:x + ps] += ensemble_p
                        count_map[:, :, y:y + ps, x:x + ps] += 1

        pred_prob = (pred_mask / count_map)[:, :, :h, :w].squeeze().cpu().numpy()
        # ------ 终极诊断代码 ------
        print("\n" + "=" * 40)
        print(f"👉 诊断信息: 预测概率图的最大值 = {pred_prob.max():.4f}")
        print(f"👉 诊断信息: 预测概率图的最小值 = {pred_prob.min():.4f}")
        print(f"👉 诊断信息: 平均置信度 = {pred_prob.mean():.4f}")

        if np.isnan(pred_prob).any():
            print("🚨 警告：模型输出了 NaN！确定模型权重已崩溃，需重新训练！")
        elif pred_prob.max() < 0.5:
            print("⚠️ 警告：模型最高置信度没过 0.5，被阈值误杀了！请检查 DEBUG 热力图。")

        # 强行保存一张不经过 0.5 阈值切断的“原始概率热力图”
        prob_heatmap = cv2.applyColorMap((pred_prob * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        cv2.imwrite(os.path.join(self.results_dir, "DEBUG_PROB_MAP.png"), prob_heatmap)
        print("📸 已保存 DEBUG_PROB_MAP.png，请去 results 文件夹查看模型到底在关注哪里！")
        print("=" * 40 + "\n")
        # -------------------------
        # 默认阈值为 0.5，但如果模型整体偏保守，则动态降低标准
        max_prob = pred_prob.max()
        if max_prob < 0.5 and max_prob > 0.1:
            # 采用最高置信度的 70% 作为动态及格线
            dynamic_thresh = max_prob * 0.70
            print(f"💡 [自适应调节] 触发动态阈值，当前分割阈值已自动降为: {dynamic_thresh:.4f}")
        elif max_prob <= 0.1:
            dynamic_thresh = 0.5  # 峰值实在太低，说明真的没变化，保持 0.5 让他全黑
        else:
            dynamic_thresh = 0.5

        # 将计算出的动态阈值传入后处理函数
        if self.var_post.get():
            final_mask = MaskPostProcessor.clean_mask(pred_prob, threshold=dynamic_thresh)
        else:
            final_mask = (pred_prob > dynamic_thresh).astype(np.uint8)

        # 🌟 应用形态学多边形清洗后处理
        final_mask = MaskPostProcessor.clean_mask(pred_prob) if self.var_post.get() else (pred_prob > 0.5).astype(
            np.uint8)

        # 绘制结果
        self.axs[1, 0].imshow(prior_vis, cmap='jet')
        self.axs[1, 1].imshow(final_mask, cmap='gray')
        self.canvas.draw()

        self.save_all_results(img1_np, img2_np, prior_vis, final_mask)

    def save_all_results(self, t1, t2, prior, mask):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(self.results_dir, timestamp)
        os.makedirs(save_dir, exist_ok=True)

        self._safe_save_image(os.path.join(save_dir, "1_T1.png"), t1)
        self._safe_save_image(os.path.join(save_dir, "2_T2.png"), t2)

        prior_colored = cv2.applyColorMap((prior * 255).astype(np.uint8), cv2.COLORMAP_JET)
        self._safe_save_image(os.path.join(save_dir, "3_Prior.png"), prior_colored, is_rgb=False)
        self._safe_save_image(os.path.join(save_dir, "4_Final_Mask.png"), (mask * 255).astype(np.uint8), is_rgb=False)

        # 保存 2x2 汇报用拼图
        fig_report, axes = plt.subplots(2, 2, figsize=(10, 10))
        axes[0, 0].imshow(t1);
        axes[0, 0].set_title("T1 Image", fontsize=14);
        axes[0, 0].axis('off')
        axes[0, 1].imshow(t2);
        axes[0, 1].set_title("T2 Image", fontsize=14);
        axes[0, 1].axis('off')
        axes[1, 0].imshow(prior, cmap='jet');
        axes[1, 0].set_title("Prior Difference", fontsize=14);
        axes[1, 0].axis('off')
        axes[1, 1].imshow(mask, cmap='gray');
        axes[1, 1].set_title("Res-Siam-UNet Prediction", fontsize=14);
        axes[1, 1].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "5_Report_Figure.png"), dpi=300, bbox_inches='tight')
        plt.close(fig_report)

        self.status_var.set(f"✅ 成功！报告图已存至: {save_dir}")


if __name__ == "__main__":
    app = CDSystemGUI()
    app.mainloop()