import torch
from dataclasses import dataclass
import torch.backends.cudnn as cudnn


@dataclass
class SystemConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    img_size: int = 512
    modality: str = 'opt'

    # 👇 新增：榨干 I5-14600K 和 64G 内存的极限性能参数
    num_workers: int = 8  # 开启 8 个子进程并行读取图片 (极速拉满)
    pin_memory: bool = True  # 开启锁页内存，让数据从内存到 GPU 显存的传输零延迟
    prefetch_factor: int = 2  # 每个 worker 预取 2 个 batch

    def get_in_channels(self):
        return 3

    def print_status(self):
        print("=" * 30)
        print("🔧 系统环境与性能引擎就绪")
        print(f"🖥️ 运算设备: {self.device}")
        print(f"📐 图像尺寸: {self.img_size}x{self.img_size}")

        # 开启 CuDNN 底层算法自动寻优，能提升网络的前向推理速度 10%~20%
        if self.device == "cuda":
            cudnn.benchmark = True
            print("⚡ CuDNN Benchmark: 开启 (硬件极速模式)")
        print("=" * 30)