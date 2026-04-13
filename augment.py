import torch
import numpy as np

class EEGTransform:
    def __init__(self, shift_max=20, noise_std=0.01, mask_len=40, freq_mask_ratio=0.2):
        self.shift_max = shift_max
        self.noise_std = noise_std
        self.mask_len = mask_len
        self.freq_mask_ratio = freq_mask_ratio
    def add_gaussian_noise(self, x):
        """1. 加噪：模拟电极接触噪声"""
        # x 形状: (14, 256)
        noise = torch.randn_like(x) * self.noise_std
        return x + noise

    def temporal_shift(self, x):
        """2. 平移：模拟想象动作起始点的不确定性"""
        shift = np.random.randint(-self.shift_max, self.shift_max + 1)
        return torch.roll(x, shifts=shift, dims=-1)

    def time_masking(self, x):
        """3. 时间掩蔽：模拟瞬时信号丢失（如眨眼干扰后的部分丢弃）"""
        x_masked = x.clone()
        # 随机选择掩蔽的起始点
        start = np.random.randint(0, x.shape[-1] - self.mask_len)
        # 将 14 个通道在这一段时间内全部归零
        x_masked[:, start : start + self.mask_len] = 0
        return x_masked

    def frequency_masking(self, x, mask_type='random'):
        """高级频率掩蔽：支持多种掩蔽模式"""
        x_masked = x.clone()

        for channel in range(x.shape[0]):
            x_fft = torch.fft.fft(x[channel])
            n_freq = len(x_fft)

            if mask_type == 'band':
                # 带通掩蔽：掩蔽特定频带
                mask_width = int(n_freq * self.freq_mask_ratio)
                start_freq = np.random.randint(0, n_freq - mask_width)
                mask = torch.ones_like(x_fft)
                mask[start_freq:start_freq + mask_width] = 0

            elif mask_type == 'random':
                # 随机频率点掩蔽
                mask = torch.ones_like(x_fft)
                n_mask = int(n_freq * self.freq_mask_ratio)
                mask_indices = np.random.choice(n_freq, n_mask, replace=False)
                mask[mask_indices] = 0

            elif mask_type == 'high_low':
                # 高低频掩蔽
                mask = torch.ones_like(x_fft)
                cutoff = int(n_freq * self.freq_mask_ratio)
                if np.random.random() > 0.5:
                    mask[:cutoff] = 0  # 掩蔽低频
                else:
                    mask[-cutoff:] = 0  # 掩蔽高频

            x_fft_masked = x_fft * mask
            x_masked[channel] = torch.fft.ifft(x_fft_masked).real

        return x_masked
    def __call__(self, x):
        """组合增强逻辑"""
        # 随机打乱执行顺序或选择性执行，增加数据多样性
        if np.random.random() > 0:
            x = self.temporal_shift(x)
        if np.random.random() > 0:
            x = self.add_gaussian_noise(x)
        #if np.random.random() > 0.3: # 掩蔽概率稍微设低一点，防止信息丢失过多
        #    x = self.time_masking(x)
        #if np.random.random() > 0.1:  # 频率掩蔽概率
        #    x = self.frequency_masking(x)
        return x