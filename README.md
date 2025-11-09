# 基于CNN的序列数据分类系统

这是一个基于深度卷积神经网络(CNN)的序列数据分类项目，用于对MATLAB .mat格式的时间序列数据进行自动分类。系统结合了残差网络、多尺度卷积、注意力机制和丰富的特征工程，实现高精度的序列分类。

## 项目结构

```
.
├── preprocessing.py      # 数据预处理和特征提取模块
├── CNN.py               # CNN模型架构（ResNet-based）
├── transformer.py        # Transformer模型架构（备用）
├── train.py             # 模型训练和评估模块
├── classify.py          # 单文件分类预测模块
├── main.py              # 主程序入口
├── README.md            # 项目说明文档
├── checkpoints/         # 模型保存目录（自动创建）
└── results/             # 结果保存目录（自动创建）
```

## 核心特性

### 🎯 高级特征工程
系统自动从原始时间序列中提取20维统计特征：
- **基本统计**: 均值、标准差、方差、最大值、最小值、峰峰值
- **峰值特征**: 峰值、峰值位置
- **半峰值宽度(FWHM)**: 绝对和归一化半峰值宽度
- **能量特征**: 总能量、绝对值和
- **形状特征**: 偏度(skewness)、峰度(kurtosis)
- **过零率**: 过零次数和归一化过零率
- **梯度特征**: 平均梯度、最大梯度

### 🏗️ 先进的CNN架构
- **残差连接**: 基于ResNet的深度网络，避免梯度消失
- **多尺度卷积**: 同时使用3x3、5x5、7x7卷积核捕获不同尺度特征
- **注意力机制**: 自适应加权重要特征
- **双分支融合**: 序列特征分支 + 统计特征分支
- **全局池化**: 平均池化和最大池化结合

### 🚀 优化的训练策略
- **余弦退火学习率**: 周期性重启，避免局部最优
- **Label Smoothing**: 减少过拟合，提高泛化能力
- **早停机制**: 自动在最佳点停止训练
- **梯度裁剪**: 防止梯度爆炸
- **数据标准化**: Z-score标准化消除尺度差异

## 功能说明

### 1. preprocessing.py
- 延迟加载机制，支持大规模数据集（15万+样本）
- 自动提取20维统计特征（半峰值宽度、方差、峰峰值等）
- Z-score标准化，消除样本间尺度差异
- 使用文件夹名称作为数据标签
- 按照8:1:1的比例划分训练集、验证集和测试集
- 多进程数据加载，加速训练

### 2. CNN.py
- 基于ResNet的深度卷积神经网络
- 4层残差块，逐步提取抽象特征
- 多尺度卷积融合，捕获不同时间尺度的模式
- 通道注意力机制，自适应特征加权
- 双分支架构：序列分支 + 统计特征分支
- 全连接层融合多源特征进行分类

### 3. train.py
- 支持特征输入的训练循环
- 余弦退火学习率调度 + 周期性重启
- Label Smoothing损失函数
- 早停机制（patience=15）
- 自动保存最佳模型
- 生成详细的分类报告和混淆矩阵
- 绘制训练曲线

### 4. classify.py
- 加载训练好的模型
- 对单个.mat文件进行分类预测
- 返回预测标签和置信度
- 支持批量预测

### 5. main.py
- 一键启动完整流程：预处理 → 训练 → 评估
- 自动保存配置文件和标签编码器
- 生成完整的训练和测试报告

## 环境要求

```bash
pip install torch numpy scipy scikit-learn matplotlib seaborn tqdm h5py
```

### 依赖包版本建议
- Python >= 3.8
- PyTorch >= 1.10
- NumPy >= 1.20
- SciPy >= 1.7
- scikit-learn >= 1.0
- matplotlib >= 3.3
- seaborn >= 0.11
- tqdm >= 4.60
- h5py >= 3.0 (用于读取MATLAB v7.3格式文件)

## 使用方法

### 方法1: 一键运行（推荐）

直接运行main.py，使用默认参数：

```bash
python main.py
```

或者自定义参数：

```bash
python main.py --data_root "你的数据路径" --epochs 100 --batch_size 64 --learning_rate 0.0001
```

### 方法2: 分步运行

#### 步骤1: 数据预处理
```python
from preprocessing import prepare_data, create_dataloaders

# 准备数据
data_dict = prepare_data(
    data_root=r'C:\Users\hcy\Desktop\毕设\长脉冲实验测试\不同脉冲宽度非线性相位',
    test_size=0.1,
    val_size=0.1,
    random_state=42
)

# 创建数据加载器
train_loader, val_loader, test_loader = create_dataloaders(data_dict, batch_size=32)
```

#### 步骤2: 创建和训练模型
```python
import torch
from transformer import create_model
from train import Trainer

# 创建模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = create_model(
    num_features=data_dict['num_features'],
    num_classes=data_dict['num_classes'],
    d_model=128,
    nhead=8,
    num_encoder_layers=4
)

# 训练模型
trainer = Trainer(model, device, learning_rate=1e-4)
history = trainer.fit(train_loader, val_loader, epochs=50)
```

#### 步骤3: 评估模型
```python
from train import evaluate_model

# 评估模型
results = evaluate_model(
    model=trainer.model,
    test_loader=test_loader,
    label_names=data_dict['label_names'],
    device=device
)
```

#### 步骤4: 使用模型进行预测
```python
from classify import classify_file

# 对单个文件进行分类
predicted_label = classify_file(
    file_path='path/to/your/file.mat',
    model_path='checkpoints/best_model.pth',
    config_path='checkpoints/config.json'
)
print(f"预测标签: {predicted_label}")
```

## 命令行参数说明

### 数据参数
- `--data_root`: 数据根目录路径（默认: 你的数据路径）
- `--test_size`: 测试集比例（默认: 0.1）
- `--val_size`: 验证集比例（默认: 0.1）
- `--random_seed`: 随机种子（默认: 42）

### 模型参数
- `--base_channels`: CNN基础通道数（默认: 64）
- `--dropout`: Dropout比率（默认: 0.3）

### 训练参数
- `--batch_size`: 批次大小（默认: 32）
- `--epochs`: 训练轮数（默认: 50）
- `--learning_rate`: 学习率（默认: 1e-3）
- `--weight_decay`: 权重衰减（默认: 1e-4）

### 其他参数
- `--device`: 训练设备，cpu或cuda（默认: 自动检测）
- `--checkpoint_dir`: 模型保存目录（默认: checkpoints）
- `--result_dir`: 结果保存目录（默认: results）

## 输出文件说明

### checkpoints/ 目录
- `best_model.pth`: 验证集上表现最好的模型
- `latest_model.pth`: 最新的模型
- `config.json`: 模型配置文件
- `label_encoder.pkl`: 标签编码器

### results/ 目录
- `training_history.png`: 训练和验证的损失/准确率曲线
- `summary.json`: 训练结果摘要
- `train_eval/`: 训练集评估结果
  - `classification_report.txt`: 分类报告
  - `confusion_matrix.png`: 混淆矩阵
- `test_eval/`: 测试集评估结果
  - `classification_report.txt`: 分类报告
  - `confusion_matrix.png`: 混淆矩阵

## 数据格式要求

### 目录结构
```
数据根目录/
├── 类别1/
│   ├── sample1.mat
│   ├── sample2.mat
│   └── ...
├── 类别2/
│   ├── sample1.mat
│   ├── sample2.mat
│   └── ...
└── ...
```

### .mat文件格式
- 支持MATLAB v7及以下版本（使用scipy.io.loadmat）
- 支持MATLAB v7.3版本（使用h5py）
- 文件中应包含序列数据（1D或2D数组）

## 特征工程详解

系统自动从每个时间序列中提取20维统计特征，这些特征与原始序列数据一起输入模型：

### 提取的特征列表

1. **基本统计特征 (6维)**
   - 均值: 信号的平均水平
   - 标准差: 信号的波动程度
   - 方差: 信号的离散程度
   - 最大值: 信号的峰值
   - 最小值: 信号的谷值
   - 峰峰值: 最大值与最小值之差

2. **峰值特征 (2维)**
   - 峰值: 绝对值最大的点
   - 归一化峰值位置: 峰值在序列中的相对位置

3. **半峰值宽度 (2维)**
   - FWHM: 半峰值宽度（Full Width at Half Maximum）
   - 归一化FWHM: 相对于序列长度的半峰值宽度

4. **能量特征 (2维)**
   - 总能量: 信号平方和
   - 绝对值和: 信号绝对值的总和

5. **形状特征 (2维)**
   - 偏度(Skewness): 分布的对称性
   - 峰度(Kurtosis): 分布的尖锐程度

6. **过零率 (2维)**
   - 过零次数: 信号穿越零点的次数
   - 归一化过零率: 相对于序列长度的过零率

7. **梯度特征 (2维)**
   - 平均梯度: 信号变化的平均速率
   - 最大梯度: 信号变化的最大速率

### 特征提取代码

```python
def extract_signal_features(signal: np.ndarray) -> np.ndarray:
    """从单个信号中提取20维特征向量"""
    features = []

    # 基本统计
    features.append(np.mean(signal))
    features.append(np.std(signal))
    features.append(np.var(signal))
    features.append(np.max(signal))
    features.append(np.min(signal))
    features.append(np.max(signal) - np.min(signal))  # 峰峰值

    # 峰值特征
    max_idx = np.argmax(np.abs(signal))
    features.append(signal[max_idx])
    features.append(max_idx / len(signal))

    # 半峰值宽度
    peak_value = np.abs(signal[max_idx])
    half_max = peak_value / 2.0
    above_half = np.where(np.abs(signal) >= half_max)[0]
    if len(above_half) > 0:
        fwhm = above_half[-1] - above_half[0]
        features.append(fwhm)
        features.append(fwhm / len(signal))
    else:
        features.append(0)
        features.append(0)

    # 能量特征
    features.append(np.sum(signal ** 2))
    features.append(np.sum(np.abs(signal)))

    # 形状特征
    mean = np.mean(signal)
    std = np.std(signal)
    if std > 1e-8:
        skewness = np.mean(((signal - mean) / std) ** 3)
        kurtosis = np.mean(((signal - mean) / std) ** 4)
    else:
        skewness = 0
        kurtosis = 0
    features.append(skewness)
    features.append(kurtosis)

    # 过零率
    zero_crossings = np.sum(np.diff(np.sign(signal)) != 0)
    features.append(zero_crossings)
    features.append(zero_crossings / len(signal))

    # 梯度特征
    gradient = np.gradient(signal)
    features.append(np.mean(np.abs(gradient)))
    features.append(np.max(np.abs(gradient)))

    return np.array(features, dtype=np.float32)
```

## 注意事项

1. **GPU加速**: 如果有NVIDIA GPU，程序会自动使用CUDA加速训练
2. **内存占用**: 根据数据量和模型大小，可能需要较大内存
3. **训练时间**: 取决于数据量、模型复杂度和硬件配置
4. **数据平衡**: 建议各类别样本数量相对均衡，以获得更好的分类效果
5. **超参数调优**: 可以根据实际效果调整学习率、模型维度等参数

## 示例：完整运行流程

```bash
# 1. 安装依赖
pip install torch numpy scipy scikit-learn matplotlib seaborn tqdm h5py

# 2. 运行训练（使用默认参数）
python main.py

# 3. 或者自定义参数运行
python main.py --epochs 100 --batch_size 64 --d_model 256 --num_encoder_layers 6

# 4. 训练完成后，使用模型进行预测
python classify.py path/to/your/test_file.mat
```

## 常见问题

### Q1: 如何修改数据路径？
A: 在`main.py`中修改`--data_root`参数，或在命令行中指定：
```bash
python main.py --data_root "你的数据路径"
```

### Q2: 训练过程中出现内存不足怎么办？
A: 尝试减小`--batch_size`参数，例如：
```bash
python main.py --batch_size 16
```

### Q3: 如何提高模型性能？
A: 可以尝试：
- 增加训练轮数 `--epochs`
- 调整模型复杂度 `--d_model`, `--num_encoder_layers`
- 实现自定义的特征工程函数
- 调整学习率 `--learning_rate`

### Q4: 如何使用训练好的模型？
A: 使用`classify.py`模块：
```python
from classify import classify_file
label = classify_file('your_file.mat')
```

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题，请联系项目维护者。

