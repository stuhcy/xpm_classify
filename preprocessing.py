"""
数据预处理模块
负责加载序列数据、标签分配、特征工程和数据集划分
"""

import os
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Dict
import warnings
import gc

warnings.filterwarnings('ignore')


class SequenceDataset(Dataset):
    """序列数据集类"""

    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        """
        Args:
            sequences: 序列数据，shape: (num_samples, seq_length, num_features)
            labels: 标签数据，shape: (num_samples,)
        """
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


class LazySequenceDataset(Dataset):
    """延迟加载的序列数据集类 - 优化内存使用，包含特征提取"""

    def __init__(self, file_paths: List[str], labels: np.ndarray, max_length: int, num_features: int,
                 normalize: bool = True, extract_features: bool = True):
        """
        Args:
            file_paths: 文件路径列表
            labels: 标签数据，shape: (num_samples,)
            max_length: 序列最大长度
            num_features: 特征数量
            normalize: 是否进行标准化
            extract_features: 是否提取额外特征
        """
        self.file_paths = file_paths
        self.labels = torch.LongTensor(labels)
        self.max_length = max_length
        self.num_features = num_features
        self.normalize = normalize
        self.extract_features = extract_features

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 动态加载数据
        file_path = self.file_paths[idx]
        data = load_mat_file(file_path)

        # 确保是2D数组
        if data.ndim == 1:
            data = data.reshape(-1, 1)

        # 提取统计特征（在标准化之前）
        if self.extract_features:
            signal_features = extract_signal_features(data.flatten())

        # 标准化数据 (Z-score normalization)
        if self.normalize:
            # 对每个序列进行标准化
            mean = data.mean(axis=0, keepdims=True)
            std = data.std(axis=0, keepdims=True)
            # 避免除以0
            std = np.where(std < 1e-8, 1.0, std)
            data = (data - mean) / std

        # 填充或截断到固定长度
        normalized = np.zeros((self.max_length, self.num_features), dtype=np.float32)
        seq_len = min(data.shape[0], self.max_length)
        normalized[:seq_len, :] = data[:seq_len, :]

        if self.extract_features:
            # 返回序列数据和提取的特征
            return torch.FloatTensor(normalized), torch.FloatTensor(signal_features), self.labels[idx]
        else:
            return torch.FloatTensor(normalized), self.labels[idx]


def load_mat_file(file_path: str) -> np.ndarray:
    """
    加载单个.mat文件

    Args:
        file_path: .mat文件路径

    Returns:
        序列数据的numpy数组
    """
    try:
        # 尝试使用scipy.io.loadmat加载
        mat_data = loadmat(file_path)

        # 过滤掉元数据，只保留实际数据
        # MATLAB文件中通常包含__header__, __version__, __globals__等元数据
        data_keys = [key for key in mat_data.keys() if not key.startswith('__')]

        if len(data_keys) == 0:
            raise ValueError(f"文件 {file_path} 中没有找到有效数据")

        # 如果有多个变量，取第一个
        data = mat_data[data_keys[0]]

        # 检查是否是结构化数组（包含't', 'x', 'peak_val', 'peak_time'等字段）
        if data.dtype.names is not None and 'x' in data.dtype.names:
            # 提取'x'字段（信号值）
            x_data = data['x'][0, 0]  # 结构化数组通常是(1,1)形状
            # 确保是1D或2D数组
            if x_data.ndim == 2 and x_data.shape[0] == 1:
                x_data = x_data.flatten()
            return x_data
        else:
            # 如果不是结构化数组，直接返回
            return np.array(data)

    except NotImplementedError:
        # 如果是MATLAB v7.3格式，需要使用h5py
        import h5py
        with h5py.File(file_path, 'r') as f:
            # 获取所有数据集名称
            data_keys = [key for key in f.keys() if not key.startswith('#')]
            if len(data_keys) == 0:
                raise ValueError(f"文件 {file_path} 中没有找到有效数据")
            data = np.array(f[data_keys[0]])
        return data


def collect_file_paths(data_root: str) -> Tuple[List[str], List[str], List[str]]:
    """
    收集所有文件路径（不加载数据）- 内存优化版本

    Args:
        data_root: 数据根目录路径

    Returns:
        file_paths: 文件路径列表
        labels: 标签列表（文件夹名称）
        label_names: 所有唯一的标签名称
    """
    file_paths = []
    labels = []
    label_names = []

    print("正在扫描数据文件...")

    # 遍历所有子文件夹
    for folder_name in sorted(os.listdir(data_root)):
        folder_path = os.path.join(data_root, folder_name)

        # 确保是文件夹
        if not os.path.isdir(folder_path):
            continue

        # 文件夹名称作为标签
        label = folder_name
        if label not in label_names:
            label_names.append(label)

        # 收集文件夹中的所有.mat文件路径
        mat_files = [f for f in os.listdir(folder_path) if f.endswith('.mat')]

        print(f"  {folder_name}: {len(mat_files)} 个文件")

        for mat_file in mat_files:
            file_path = os.path.join(folder_path, mat_file)
            file_paths.append(file_path)
            labels.append(label)

    print(f"\n总共找到 {len(file_paths)} 个样本，{len(label_names)} 个类别")
    print(f"类别: {label_names}")

    return file_paths, labels, label_names


def load_data_from_folders(data_root: str) -> Tuple[List[np.ndarray], List[str], List[str]]:
    """
    从文件夹结构中加载所有数据

    Args:
        data_root: 数据根目录路径

    Returns:
        sequences: 序列数据列表
        labels: 标签列表（文件夹名称）
        label_names: 所有唯一的标签名称
    """
    from tqdm import tqdm

    sequences = []
    labels = []
    label_names = []

    # 遍历所有子文件夹
    for folder_name in sorted(os.listdir(data_root)):
        folder_path = os.path.join(data_root, folder_name)

        # 确保是文件夹
        if not os.path.isdir(folder_path):
            continue

        # 文件夹名称作为标签
        label = folder_name
        if label not in label_names:
            label_names.append(label)

        # 遍历文件夹中的所有.mat文件
        mat_files = [f for f in os.listdir(folder_path) if f.endswith('.mat')]

        print(f"正在加载文件夹: {folder_name} ({len(mat_files)} 个文件)")

        # 使用tqdm显示进度
        for mat_file in tqdm(mat_files, desc=f"  {folder_name}", ncols=100):
            file_path = os.path.join(folder_path, mat_file)
            try:
                data = load_mat_file(file_path)
                sequences.append(data)
                labels.append(label)
            except Exception as e:
                print(f"\n警告: 加载文件 {file_path} 失败: {str(e)}")
                continue

        print(f"  完成: 成功加载 {len([l for l in labels if l == label])} 个样本\n")

    print(f"总共加载了 {len(sequences)} 个样本，{len(label_names)} 个类别")
    print(f"类别: {label_names}")

    return sequences, labels, label_names


def extract_signal_features(signal: np.ndarray) -> np.ndarray:
    """
    从单个信号中提取特征

    Args:
        signal: 1D信号数组

    Returns:
        特征向量 (20维)
    """
    features = []

    # 确保是1D数组
    if signal.ndim > 1:
        signal = signal.flatten()

    # 1. 基本统计特征
    features.append(np.mean(signal))  # 均值
    features.append(np.std(signal))   # 标准差
    features.append(np.var(signal))   # 方差
    features.append(np.max(signal))   # 最大值
    features.append(np.min(signal))   # 最小值
    features.append(np.max(signal) - np.min(signal))  # 峰峰值

    # 2. 峰值相关特征
    max_idx = np.argmax(np.abs(signal))
    features.append(signal[max_idx])  # 峰值
    features.append(max_idx / len(signal))  # 归一化峰值位置

    # 3. 半峰值宽度 (FWHM - Full Width at Half Maximum)
    peak_value = np.abs(signal[max_idx])
    half_max = peak_value / 2.0

    # 找到半峰值点
    above_half = np.where(np.abs(signal) >= half_max)[0]
    if len(above_half) > 0:
        fwhm = above_half[-1] - above_half[0]
        features.append(fwhm)  # 半峰值宽度
        features.append(fwhm / len(signal))  # 归一化半峰值宽度
    else:
        features.append(0)
        features.append(0)

    # 4. 能量特征
    features.append(np.sum(signal ** 2))  # 总能量
    features.append(np.sum(np.abs(signal)))  # 绝对值和

    # 5. 形状特征
    # 偏度 (skewness) 和 峰度 (kurtosis)
    mean = np.mean(signal)
    std = np.std(signal)
    if std > 1e-8:
        skewness = np.mean(((signal - mean) / std) ** 3)
        kurtosis = np.mean(((signal - mean) / std) ** 4)
    else:
        skewness = 0
        kurtosis = 0
    features.append(skewness)  # 偏度
    features.append(kurtosis)  # 峰度

    # 6. 过零率
    zero_crossings = np.sum(np.diff(np.sign(signal)) != 0)
    features.append(zero_crossings)  # 过零次数
    features.append(zero_crossings / len(signal))  # 归一化过零率

    # 7. 梯度特征
    gradient = np.gradient(signal)
    features.append(np.mean(np.abs(gradient)))  # 平均梯度
    features.append(np.max(np.abs(gradient)))   # 最大梯度

    return np.array(features, dtype=np.float32)


def feature_engineering(sequences: List[np.ndarray]) -> List[np.ndarray]:
    """
    特征工程函数（占位符）

    Args:
        sequences: 原始序列数据列表

    Returns:
        处理后的序列数据列表
    """
    # TODO: 在这里添加特征工程逻辑
    # 例如：归一化、滤波、特征提取等

    # 移除print语句以避免在延迟加载时产生大量输出
    return sequences


def normalize_sequences(sequences: List[np.ndarray]) -> np.ndarray:
    """
    标准化序列数据，使所有序列具有相同的形状

    Args:
        sequences: 序列数据列表

    Returns:
        标准化后的numpy数组，shape: (num_samples, max_seq_length, num_features)
    """
    # 确定最大序列长度和特征维度
    max_length = 0
    num_features = None

    for seq in sequences:
        # 确保是2D数组 (seq_length, num_features)
        if seq.ndim == 1:
            seq = seq.reshape(-1, 1)

        max_length = max(max_length, seq.shape[0])

        if num_features is None:
            num_features = seq.shape[1] if seq.ndim > 1 else 1

    # 创建填充后的数组
    normalized = np.zeros((len(sequences), max_length, num_features))

    for i, seq in enumerate(sequences):
        # 确保是2D数组
        if seq.ndim == 1:
            seq = seq.reshape(-1, 1)

        seq_len = seq.shape[0]
        normalized[i, :seq_len, :] = seq

    print(f"序列标准化: shape = {normalized.shape}")
    return normalized


def prepare_data(data_root: str,
                 test_size: float = 0.1,
                 val_size: float = 0.1,
                 random_state: int = 42) -> Dict:
    """
    准备训练、验证和测试数据

    Args:
        data_root: 数据根目录
        test_size: 测试集比例
        val_size: 验证集比例
        random_state: 随机种子

    Returns:
        包含数据集、标签编码器等信息的字典
    """
    # 1. 加载数据
    print("=" * 50)
    print("步骤 1: 加载数据")
    print("=" * 50)
    sequences, labels, label_names = load_data_from_folders(data_root)

    # 2. 特征工程
    print("\n" + "=" * 50)
    print("步骤 2: 特征工程")
    print("=" * 50)
    sequences = feature_engineering(sequences)

    # 3. 标准化序列
    print("\n" + "=" * 50)
    print("步骤 3: 标准化序列")
    print("=" * 50)
    sequences = normalize_sequences(sequences)

    # 4. 编码标签
    print("\n" + "=" * 50)
    print("步骤 4: 编码标签")
    print("=" * 50)
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    print(f"标签映射:")
    for i, label in enumerate(label_encoder.classes_):
        print(f"  {label} -> {i}")

    # 5. 划分数据集 (8:1:1)
    print("\n" + "=" * 50)
    print("步骤 5: 划分数据集")
    print("=" * 50)

    # 首先分离出测试集
    X_temp, X_test, y_temp, y_test = train_test_split(
        sequences, encoded_labels,
        test_size=test_size,
        random_state=random_state,
        stratify=encoded_labels
    )

    # 然后从剩余数据中分离出验证集
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=y_temp
    )

    print(f"训练集: {len(X_train)} 样本")
    print(f"验证集: {len(X_val)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    # 6. 创建数据集对象
    train_dataset = SequenceDataset(X_train, y_train)
    val_dataset = SequenceDataset(X_val, y_val)
    test_dataset = SequenceDataset(X_test, y_test)

    return {
        'train_dataset': train_dataset,
        'val_dataset': val_dataset,
        'test_dataset': test_dataset,
        'label_encoder': label_encoder,
        'num_classes': len(label_encoder.classes_),
        'seq_length': sequences.shape[1],
        'num_features': sequences.shape[2],
        'label_names': label_encoder.classes_.tolist()
    }


def prepare_data_lazy(data_root: str,
                      test_size: float = 0.1,
                      val_size: float = 0.1,
                      random_state: int = 42,
                      sample_size: int = 1000) -> Dict:
    """
    准备训练、验证和测试数据 - 内存优化版本（延迟加载）

    Args:
        data_root: 数据根目录
        test_size: 测试集比例
        val_size: 验证集比例
        random_state: 随机种子
        sample_size: 用于确定序列长度的采样数量

    Returns:
        包含数据集、标签编码器等信息的字典
    """
    # 1. 收集文件路径（不加载数据）
    print("=" * 50)
    print("步骤 1: 扫描数据文件")
    print("=" * 50)
    file_paths, labels, label_names = collect_file_paths(data_root)

    # 2. 编码标签
    print("\n" + "=" * 50)
    print("步骤 2: 编码标签")
    print("=" * 50)
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    print(f"标签映射:")
    for i, label in enumerate(label_encoder.classes_):
        print(f"  {label} -> {i}")

    # 3. 采样部分数据以确定序列长度和特征维度
    print("\n" + "=" * 50)
    print("步骤 3: 采样数据以确定序列参数")
    print("=" * 50)

    sample_indices = np.random.choice(len(file_paths),
                                     min(sample_size, len(file_paths)),
                                     replace=False)

    max_length = 0
    num_features = 1

    print(f"正在采样 {len(sample_indices)} 个文件...")
    for idx in sample_indices:
        try:
            data = load_mat_file(file_paths[idx])
            data = feature_engineering([data])[0]
            if data.ndim == 1:
                data = data.reshape(-1, 1)
            max_length = max(max_length, data.shape[0])
            num_features = data.shape[1] if data.ndim > 1 else 1
        except Exception as e:
            continue

    print(f"确定的序列参数: max_length={max_length}, num_features={num_features}")

    # 4. 划分数据集索引 (8:1:1)
    print("\n" + "=" * 50)
    print("步骤 4: 划分数据集")
    print("=" * 50)

    # 首先分离出测试集
    indices = np.arange(len(file_paths))
    idx_temp, idx_test, y_temp, y_test = train_test_split(
        indices, encoded_labels,
        test_size=test_size,
        random_state=random_state,
        stratify=encoded_labels
    )

    # 然后从剩余数据中分离出验证集
    val_size_adjusted = val_size / (1 - test_size)
    idx_train, idx_val, y_train, y_val = train_test_split(
        idx_temp, y_temp,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=y_temp
    )

    print(f"训练集: {len(idx_train)} 样本")
    print(f"验证集: {len(idx_val)} 样本")
    print(f"测试集: {len(idx_test)} 样本")

    # 5. 创建延迟加载数据集对象
    print("\n" + "=" * 50)
    print("步骤 5: 创建数据集对象")
    print("=" * 50)

    train_paths = [file_paths[i] for i in idx_train]
    val_paths = [file_paths[i] for i in idx_val]
    test_paths = [file_paths[i] for i in idx_test]

    # 启用数据标准化
    train_dataset = LazySequenceDataset(train_paths, y_train, max_length, num_features, normalize=True)
    val_dataset = LazySequenceDataset(val_paths, y_val, max_length, num_features, normalize=True)
    test_dataset = LazySequenceDataset(test_paths, y_test, max_length, num_features, normalize=True)

    print("数据集创建完成（使用延迟加载模式）")

    # 清理内存
    gc.collect()

    return {
        'train_dataset': train_dataset,
        'val_dataset': val_dataset,
        'test_dataset': test_dataset,
        'label_encoder': label_encoder,
        'num_classes': len(label_encoder.classes_),
        'seq_length': max_length,
        'num_features': num_features,
        'label_names': label_encoder.classes_.tolist()
    }



def create_dataloaders(data_dict: Dict, batch_size: int = 32, num_workers: int = 0) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建数据加载器

    Args:
        data_dict: prepare_data返回的数据字典
        batch_size: 批次大小
        num_workers: 数据加载的工作进程数

    Returns:
        train_loader, val_loader, test_loader
    """
    train_loader = DataLoader(
        data_dict['train_dataset'],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_loader = DataLoader(
        data_dict['val_dataset'],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    test_loader = DataLoader(
        data_dict['test_dataset'],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试代码
    data_root = r"C:\Users\hcy\Desktop\毕设\长脉冲实验测试\不同脉冲宽度非线性相位"

    # 准备数据
    data_dict = prepare_data(data_root)

    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(data_dict, batch_size=16)

    print("\n" + "=" * 50)
    print("数据加载器创建完成")
    print("=" * 50)
    print(f"训练批次数: {len(train_loader)}")
    print(f"验证批次数: {len(val_loader)}")
    print(f"测试批次数: {len(test_loader)}")

