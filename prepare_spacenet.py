import os
import glob
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
import cv2
import numpy as np
from tqdm import tqdm


class SpaceNetEngineer:
    def __init__(self, raw_dir, output_dir):
        """
        专门针对 SpaceNet 7 时间序列数据集的清洗转换工具
        :param raw_dir: SpaceNet 7 的 train 根目录 (包含各个地理区域文件夹)
        :param output_dir: 转换后的标准数据集输出目录
        """
        self.raw_dir = raw_dir
        self.output_dir = output_dir

        # 预训练只需要 train 的 A 和 B (不需要 label)
        self.out_A_dir = os.path.join(output_dir, 'train', 'A')
        self.out_B_dir = os.path.join(output_dir, 'train', 'B')

    # 🛡️ 防中文路径读取装甲
    def _safe_read_image(self, path):
        if not os.path.exists(path): return None
        img_data = np.fromfile(path, dtype=np.uint8)
        img_bgr = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        if img_bgr is None: return None
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 🛡️ 防中文路径写入装甲
    def _safe_save_image(self, save_path, img_array):
        if len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        cv2.imencode('.png', img_array)[1].tofile(save_path)

    def prepare_dirs(self):
        os.makedirs(self.out_A_dir, exist_ok=True)
        os.makedirs(self.out_B_dir, exist_ok=True)

    def process_dataset(self):
        self.prepare_dirs()

        # 获取所有地理区域的文件夹
        location_folders = [f.path for f in os.scandir(self.raw_dir) if f.is_dir()]
        if not location_folders:
            print("⚠️ 未在指定的 raw_dir 中找到区域文件夹，请检查路径！")
            return

        print(f"🌍 发现 {len(location_folders)} 个 SpaceNet 7 地理区域，开始构建时序图像对...")

        total_pairs = 0
        skipped = 0

        pbar = tqdm(location_folders, desc="处理区域进度")
        for loc_folder in pbar:
            loc_name = os.path.basename(loc_folder)
            img_dir = os.path.join(loc_folder, 'images')

            if not os.path.exists(img_dir):
                continue

            # 获取该区域下的所有 tif 影像
            tif_files = glob.glob(os.path.join(img_dir, '*.tif'))

            # 关键：按文件名排序，确保时间序列正确 (2018_01, 2018_02...)
            tif_files.sort()

            # 如果少于2张图，无法构成一对，跳过
            if len(tif_files) < 2:
                continue

            # 滑动时间窗构建相邻月份的图像对
            for i in range(len(tif_files) - 1):
                t1_path = tif_files[i]
                t2_path = tif_files[i + 1]

                # 提取月份标识用于命名 (例如从文件名中提取 '2018_01' 和 '2018_02')
                t1_name = os.path.basename(t1_path).split('_mosaic_')[0].replace('global_monthly_', '')
                t2_name = os.path.basename(t2_path).split('_mosaic_')[0].replace('global_monthly_', '')

                # 读取图像
                img_t1 = self._safe_read_image(t1_path)
                img_t2 = self._safe_read_image(t2_path)

                if img_t1 is None or img_t2 is None:
                    skipped += 1
                    continue

                # 统一保存尺寸为 1024x1024 (SpaceNet 7 原图大小)，后续在 DataLoader 里随便切
                pair_filename = f"{loc_name}_{t1_name}_to_{t2_name}.png"

                out_t1_path = os.path.join(self.out_A_dir, pair_filename)
                out_t2_path = os.path.join(self.out_B_dir, pair_filename)

                self._safe_save_image(out_t1_path, img_t1)
                self._safe_save_image(out_t2_path, img_t2)

                total_pairs += 1

            pbar.set_postfix({"生成样本对": total_pairs, "异常跳过": skipped})

        print("\n✅ SpaceNet 7 时序预训练集转换完毕！")
        print(f"🚀 共生成 {total_pairs} 对连续月份的演变样本。")
        print(f"📁 请确保 pretrain.py 中的 BASE_DATA_DIR 指向: {os.path.abspath(self.output_dir)}")


if __name__ == "__main__":
    # 【请在这里修改为你的真实路径】
    # 指向包含 L15-xxx 等文件夹的根目录，参考你的截图
    RAW_SPACENET_DIR = r"D:\长江大学\25-26第二学年\shuju\SpaceNet 7"

    # 转换后给 pretrain.py 使用的数据集目录
    OUTPUT_PRETRAIN_DIR = r".dataset\SpaceNet 7"

    engineer = SpaceNetEngineer(
        raw_dir=RAW_SPACENET_DIR,
        output_dir=OUTPUT_PRETRAIN_DIR
    )

    engineer.process_dataset()