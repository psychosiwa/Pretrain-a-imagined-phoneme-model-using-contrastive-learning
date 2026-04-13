#import torch
#import torch.nn as nn
#import numpy as np
#from sklearn.linear_model import LogisticRegression
#from sklearn.svm import SVC
#from sklearn.model_selection import train_test_split
#from sklearn.metrics import accuracy_score
#import model
#import dataloader
#
#class DownstreamClassifier:
#    def __init__(self, checkpoint_step=4000):
#        """初始化预训练模型"""
#        # 加载预训练的encoder
#        self.encoder = model.Encoder()
#        self.encoder.load_state_dict(torch.load(f'./checkpoints/-encoder-{checkpoint_step}.pth'))
#        self.encoder.eval()
#
#        # 冻结encoder参数（不进行微调）
#        for param in self.encoder.parameters():
#            param.requires_grad = False
#
#        print(f"成功加载预训练模型 checkpoint-{checkpoint_step}")
#
#    def extract_features(self, data_loader):
#        """提取特征表示"""
#        features = []
#        labels = []
#
#        with torch.no_grad():
#            for batch_data, batch_labels in data_loader:
#                if torch.cuda.is_available():
#                    batch_data = batch_data.cuda()
#                    self.encoder = self.encoder.cuda()
#
#                # 提取特征
#                batch_features = self.encoder(batch_data)
#                features.append(batch_features.cpu().numpy())
#                labels.append(batch_labels.numpy())
#
#        features = np.concatenate(features, axis=0)
#        labels = np.concatenate(labels, axis=0)
#
#        return features, labels
#
#    def train_classifier(self, features, labels, classifier_type='logistic'):
#        """训练分类器"""
#        # 划分训练测试集
#        X_train, X_test, y_train, y_test = train_test_split(
#            features, labels, test_size=0.2, random_state=42, stratify=labels
#        )
#
#        if classifier_type == 'logistic':
#            clf = LogisticRegression(max_iter=1000, random_state=42)
#        elif classifier_type == 'svm':
#            clf = SVC(kernel='linear', random_state=42)
#        else:
#            raise ValueError("不支持的分类器类型")
#
#        clf.fit(X_train, y_train)
#        y_pred = clf.predict(X_test)
#        accuracy = accuracy_score(y_test, y_pred)
#
#        print(f"{classifier_type} 分类器准确率: {accuracy:.4f}")
#        return clf, accuracy
#
## 使用示例
#if __name__ == "__main__":
#    # 1. 加载预训练模型
#    downstream_model = DownstreamClassifier(checkpoint_step=4000)
#
#    # 2. 准备数据（需要修改dataloader返回标签）
#    # 这里假设你有带标签的数据
#    # train_data, train_labels = dataloader.prepare_labeled_data()
#    # train_loader = DataLoader(YourDataset(train_data, train_labels), batch_size=32)
#
#    # 3. 提取特征
#    # features, labels = downstream_model.extract_features(train_loader)
#
#    # 4. 训练分类器
#    # clf, accuracy = downstream_model.train_classifier(features, labels)
#
#    print("下游任务框架已准备就绪！")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import data_trim
import data_preprocess
import model
import dataloder_downstram
from sklearn.model_selection import train_test_split
# ==========================================
# 1. 模型定义部分
# ==========================================

class EEGEncoder(nn.Module):
    """
    这里是你的 SimCLR Encoder 占位符。
    实际使用时，请替换为你训练好的那个 1D-CNN。
    """

    def __init__(self, checkpoint_feature='0.01_32_noise+shift+pre', checkpoint_step=6000):
        super(EEGEncoder, self).__init__()
        # 一个简单的 3 层 CNN 示例
        self.encoder = model.Encoder()
        self.encoder.load_state_dict(torch.load(f'./checkpoints_{checkpoint_feature}/-encoder-{checkpoint_step}.pth'))
        self.encoder.eval()

       #for param in self.encoder.parameters():
       #    param.requires_grad = False

    def forward(self, x):
        x = self.encoder(x)
        return x  # (Batch, 128)


class LinearClassifier(nn.Module):
    """
    线性分类头：只包含一个全连接层
    """

    def __init__(self, feature_dim=64*256, num_classes=16):
        super(LinearClassifier, self).__init__()
        self.fc1 = nn.Linear(feature_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        return self.fc2(self.fc1(x))


class DownstreamModel(nn.Module):
    """
    将 Encoder 和 Classifier 拼装在一起
    """

    def __init__(self, encoder, classifier):
        super(DownstreamModel, self).__init__()
        self.encoder = encoder
        self.classifier = classifier

    def forward(self, x):
        # 1. 提取特征 (Feature Extraction)
        # 注意：这里我们不希望 Encoder 更新梯度，所以用 no_grad 并不够，
        # 需要在训练循环中通过 optimizer 控制，或者设置 requires_grad=False
        features = self.encoder(x)

        # 2. 线性分类
        logits = self.classifier(features)
        return logits


# ==========================================
# 2. 辅助函数：冻结编码器
# ==========================================
def freeze_encoder(model):
    """
    冻结 Encoder 的所有参数，确保只训练分类头。
    这是 Linear Probing 的核心。
    """
    for param in model.encoder.parameters():
        param.requires_grad = False
    print("Encoder parameters frozen.")


# ==========================================
# 3. 训练与评估循环
# ==========================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    # 关键：即使模型在 .train() 模式，我们也要把 Encoder 设为 .eval()
    # 这样 BatchNorm 层会使用全局统计量，而不是当前 Batch 的统计量
    model.encoder.eval()

    total_loss = 0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return total_loss / len(loader), 100. * correct / total


def evaluate(model, loader, criterion, device):
    model.eval()  # 全部设为评估模式
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    return total_loss / len(loader), 100. * correct / total


# ==========================================
# 4. 主程序运行逻辑
# ==========================================
if __name__ == "__main__":
    # 配置
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 32
    LR = 3e-3  # 线性分类通常可以用稍大一点的学习率
    EPOCHS = 200
    NUM_CLASSES = 16  # 你的音素类别数
    FEATURE_DIM = 256

    print(f"Running on {DEVICE}")

    # --- A. 准备数据 (这里用随机数据模拟你的 DataLoader) ---
    # 请替换为你真实的 train_loader 和 val_loader
    data, labels =dataloder_downstram.prepare_data("D:/Data/EEG/FEIS-main/data_eeg/")
    data = data_preprocess.preprocess(data)
    # 自动端点检测与裁剪
    data = data_trim.trim_data(data)
    data = torch.from_numpy(data).float()
    X_train, X_val, y_train, y_val = train_test_split(
        data, labels, test_size=0.2, random_state=42, stratify=labels
    )

    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_ds = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # --- B. 初始化模型 ---
    # 1. 实例化 Encoder
    encoder = EEGEncoder()

    # 2. 【关键步骤】加载 SimCLR 预训练权重
    # encoder.load_state_dict(torch.load("simclr_encoder_best.pth"))
    # print("Pre-trained SSL weights loaded.")

    # 3. 实例化分类器
    classifier = LinearClassifier(feature_dim=FEATURE_DIM, num_classes=NUM_CLASSES)

    # 4. 组合模型
    model = DownstreamModel(encoder, classifier).to(DEVICE)

    # --- C. 冻结 Encoder ---
    freeze_encoder(model)

    # --- D. 定义优化器 ---
    # 注意：我们只把 classifier 的参数传给优化器！
    # 如果把 encoder 的参数也传进去，虽然 requires_grad=False 不会更新，但会占用显存
    optimizer = optim.Adam(model.classifier.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # --- E. 开始训练 ---
    print("\nStarting Linear Probing...")
    best_acc = 0.0

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)

        if val_acc > best_acc:
            best_acc = val_acc
            # 保存最好的线性分类器
            torch.save(model.state_dict(), "linear_probe_best21_pre.pth")

        print(f"Epoch [{epoch + 1}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    print(f"\nTraining Finished. Best Validation Accuracy: {best_acc:.2f}%")