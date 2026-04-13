import torch
from torch.utils.data import Dataset, DataLoader

import pandas as pd
import numpy as np
import os
import torch



def process_subject_csv(file_path, channels, window_size=256):
    """读取单个CSV，滤波并切分成256点的小块"""
    df = pd.read_csv(file_path)

    # 1. 提取脑电通道数据 (14通道)
    data = df[channels].values.T  # 形状: (14, Total_Points)
    labels = df['Label'].values  # 假设CSV中有label列

    ## 2. 离线带通滤波 (1-40Hz) - 必须在切分前做，防止边缘伪迹
    # nyq = 0.5 * 256.0
    # b, a = butter(4, [1.0/nyq, 40.0/nyq], btype='band')
    # data_filtered = filtfilt(b, a, data, axis=-1)

    # 3. 计算可以完整切分出的片段数
    num_chunks = data.shape[1] // window_size

    # 4. 矩阵重组 (Reshape)
    # 截断多余点 -> (14, num_chunks * 256) -> (14, num_chunks, 256) -> (num_chunks, 14, 256)
    x = data[:, :num_chunks * window_size]
    x = x.reshape(len(channels), num_chunks, window_size).transpose(1, 0, 2)

    # 5. 标签同步 (取每个片段中间点的标签作为该片段标签，或者根据实验逻辑取repeat)
    # 这里假设原始CSV每256个点对应一个稳定的label
    y = labels[::window_size][:num_chunks]

    return x, y


# 定义你的14个标准通道
eeg_channels = ['F3', 'FC5', 'AF3', 'F7', 'T7', 'P7', 'O1',
                'O2', 'P8', 'T8', 'F8', 'AF4', 'FC6', 'F4']


def prepare_data(data_root):
    # 包含所有 20 个被试
    subject_ids = range(1, 21)

    x_list, y_list = [], []

    # 循环加载所有被试数据
    for sid in subject_ids:
        path = os.path.join(data_root, f"{sid:02d}", "thinking.csv")
        if os.path.exists(path):
            # 假设 process_subject_csv 返回的是 numpy 数组
            x, y = process_subject_csv(path, eeg_channels)
            x_list.append(x)
            y_list.append(y)

    # 垂直堆叠所有数据
    all_x = np.concatenate(x_list, axis=0)
    all_y = np.concatenate(y_list, axis=0)

    # --- Z-Score 归一化 ---
    # axis=(0, 2) 针对 (样本, 通道, 时间步) 结构，计算每个通道在所有样本和时间上的均值
    mean = np.mean(all_x, axis=(0, 2), keepdims=True)
    std = np.std(all_x, axis=(0, 2), keepdims=True)

    all_x = (all_x - mean) / (std + 1e-6)

    # 直接返回矩阵和归一化参数
    return all_x #, all_y, mean, std


# 运行加载
#train_data = prepare_data("D:/Data/EEG/FEIS-main/data_eeg/")

#print(f"数据加载完成！总样本数: {train_data.shape[0]}, 特征形状: {train_data.shape[1:]}")


##数据增强版
# class SSLEEGDataset(Dataset):
#    def __init__(self, x, window_size=200):
#        """
#        x: (N, 14, 256) 归一化后的数据
#        window_size: 裁剪出的子窗口长度 (例如 200 点 = 约 0.8s)
#        """
#        self.x = torch.from_numpy(x).float()
#        self.window_size = window_size
#        self.max_start = 256 - window_size
#
#    def __len__(self):
#        return len(self.x)
#
#    def __getitem__(self, idx):
#        trial = self.x[idx] # (14, 256)
#
#        # 随机生成两个不同的起始点
#        start1 = np.random.randint(0, self.max_start + 1)
#        start2 = np.random.randint(0, self.max_start + 1)
#
#        # 构造正样本对 (Positive Pair)
#        view1 = trial[:, start1 : start1 + self.window_size]
#        view2 = trial[:, start2 : start2 + self.window_size]
#
#        return view1, view2

class SSLEEGDataset(Dataset):
    def __init__(self, x):
        """
        x: (N, 14, 256) 归一化后的数据
        window_size: 裁剪出的子窗口长度 (例如 200 点 = 约 0.8s)
        """
        self.x = torch.from_numpy(x).float()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x = self.x[idx]  # (14, 256)

        return x




