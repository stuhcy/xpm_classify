"""
基于CNN的序列分类模型
适用于时间序列数据的分类任务
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """残差块"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class CNNClassifier(nn.Module):
    """
    基于CNN的序列分类器
    结合了残差连接、多尺度卷积和注意力机制
    """
    
    def __init__(self, 
                 num_features: int = 1,
                 num_classes: int = 8,
                 feature_dim: int = 20,
                 base_channels: int = 64,
                 dropout: float = 0.3):
        """
        Args:
            num_features: 输入特征维度
            num_classes: 分类类别数
            feature_dim: 提取的统计特征维度
            base_channels: 基础通道数
            dropout: Dropout比率
        """
        super(CNNClassifier, self).__init__()
        
        self.num_features = num_features
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        
        # ========== 序列处理分支 ==========
        # 初始卷积层
        self.conv1 = nn.Conv1d(num_features, base_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # 残差块层
        # Layer 1
        self.layer1 = self._make_layer(base_channels, base_channels, 2, stride=1)
        
        # Layer 2
        self.layer2 = self._make_layer(base_channels, base_channels * 2, 2, stride=2)
        
        # Layer 3
        self.layer3 = self._make_layer(base_channels * 2, base_channels * 4, 2, stride=2)
        
        # Layer 4
        self.layer4 = self._make_layer(base_channels * 4, base_channels * 8, 2, stride=2)
        
        # 多尺度卷积
        self.multi_scale_conv1 = nn.Conv1d(base_channels * 8, base_channels * 4, kernel_size=3, padding=1)
        self.multi_scale_conv2 = nn.Conv1d(base_channels * 8, base_channels * 4, kernel_size=5, padding=2)
        self.multi_scale_conv3 = nn.Conv1d(base_channels * 8, base_channels * 4, kernel_size=7, padding=3)
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Conv1d(base_channels * 12, base_channels * 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels * 4, base_channels * 12, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 全局池化
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        
        # ========== 特征处理分支 ==========
        self.feature_fc = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # ========== 融合和分类层 ==========
        # 序列特征维度: base_channels * 12 * 2 (avg + max pooling)
        # 统计特征维度: 256
        fusion_dim = base_channels * 12 * 2 + 256
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        """构建残差层"""
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride=stride, downsample=downsample))
        
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x, features=None):
        """
        前向传播
        
        Args:
            x: 序列数据，shape: (batch_size, seq_length, num_features)
            features: 提取的统计特征，shape: (batch_size, feature_dim)
            
        Returns:
            分类logits，shape: (batch_size, num_classes)
        """
        # 转换维度: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.transpose(1, 2)
        
        # ========== 序列处理分支 ==========
        # 初始卷积
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # 残差块
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # 多尺度卷积
        x1 = self.multi_scale_conv1(x)
        x2 = self.multi_scale_conv2(x)
        x3 = self.multi_scale_conv3(x)
        
        # 拼接多尺度特征
        x_multi = torch.cat([x1, x2, x3], dim=1)
        
        # 注意力机制
        attention_weights = self.attention(x_multi)
        x_multi = x_multi * attention_weights
        
        # 全局池化
        x_avg = self.global_avg_pool(x_multi).squeeze(-1)
        x_max = self.global_max_pool(x_multi).squeeze(-1)
        
        # 拼接池化特征
        seq_features = torch.cat([x_avg, x_max], dim=1)
        
        # ========== 特征处理分支 ==========
        if features is not None:
            stat_features = self.feature_fc(features)
            
            # 融合序列特征和统计特征
            combined_features = torch.cat([seq_features, stat_features], dim=1)
        else:
            combined_features = seq_features
        
        # ========== 分类 ==========
        output = self.classifier(combined_features)
        
        return output


def create_cnn_model(num_features: int = 1,
                     num_classes: int = 8,
                     feature_dim: int = 18,
                     base_channels: int = 64,
                     dropout: float = 0.3) -> CNNClassifier:
    """
    创建CNN分类模型
    
    Args:
        num_features: 输入特征维度
        num_classes: 分类类别数
        feature_dim: 提取的统计特征维度
        base_channels: 基础通道数
        dropout: Dropout比率
        
    Returns:
        CNN模型实例
    """
    model = CNNClassifier(
        num_features=num_features,
        num_classes=num_classes,
        feature_dim=feature_dim,
        base_channels=base_channels,
        dropout=dropout
    )
    
    return model


if __name__ == "__main__":
    # 测试模型
    batch_size = 4
    seq_length = 1501
    num_features = 1
    feature_dim = 20
    num_classes = 8
    
    # 创建模型
    model = create_cnn_model(
        num_features=num_features,
        num_classes=num_classes,
        feature_dim=feature_dim
    )
    
    # 创建测试数据
    x = torch.randn(batch_size, seq_length, num_features)
    features = torch.randn(batch_size, feature_dim)
    
    # 前向传播
    output = model(x, features)
    
    print(f"输入序列形状: {x.shape}")
    print(f"输入特征形状: {features.shape}")
    print(f"输出形状: {output.shape}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n模型参数量:")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")

