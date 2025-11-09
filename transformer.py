"""
Transformer模型模块
用于序列数据分类的Transformer架构
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """位置编码层"""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: 模型维度
            max_len: 最大序列长度
            dropout: dropout比率
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: shape (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    """基于Transformer的序列分类器"""
    
    def __init__(self, 
                 num_features: int,
                 num_classes: int,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_encoder_layers: int = 4,
                 dim_feedforward: int = 512,
                 dropout: float = 0.1,
                 max_seq_length: int = 5000):
        """
        Args:
            num_features: 输入特征维度
            num_classes: 分类类别数
            d_model: Transformer模型维度
            nhead: 多头注意力的头数
            num_encoder_layers: Transformer编码器层数
            dim_feedforward: 前馈网络维度
            dropout: dropout比率
            max_seq_length: 最大序列长度
        """
        super(TransformerClassifier, self).__init__()
        
        self.d_model = d_model
        self.num_features = num_features
        
        # 输入投影层：将输入特征映射到d_model维度
        self.input_projection = nn.Linear(num_features, d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, max_seq_length, dropout)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True  # 使用batch_first格式
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x, src_key_padding_mask=None):
        """
        前向传播
        
        Args:
            x: 输入序列，shape: (batch_size, seq_len, num_features)
            src_key_padding_mask: 填充掩码，shape: (batch_size, seq_len)
                                  True表示该位置是填充值，应该被忽略
        
        Returns:
            输出logits，shape: (batch_size, num_classes)
        """
        # 输入投影
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        
        # 添加位置编码
        x = self.pos_encoder(x)
        
        # Transformer编码
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        # x shape: (batch_size, seq_len, d_model)
        
        # 全局平均池化
        if src_key_padding_mask is not None:
            # 如果有padding mask，只对非padding位置求平均
            mask = (~src_key_padding_mask).unsqueeze(-1).float()  # (batch_size, seq_len, 1)
            x = (x * mask).sum(dim=1) / mask.sum(dim=1)  # (batch_size, d_model)
        else:
            # 否则对所有位置求平均
            x = x.mean(dim=1)  # (batch_size, d_model)
        
        # 分类
        logits = self.classifier(x)  # (batch_size, num_classes)
        
        return logits
    
    def get_attention_weights(self, x, src_key_padding_mask=None):
        """
        获取注意力权重（用于可视化）
        
        Args:
            x: 输入序列
            src_key_padding_mask: 填充掩码
            
        Returns:
            注意力权重列表
        """
        # 这个方法需要修改transformer_encoder来返回注意力权重
        # 这里提供一个简化版本
        pass


def create_model(num_features: int, 
                 num_classes: int,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_encoder_layers: int = 4,
                 dim_feedforward: int = 512,
                 dropout: float = 0.1,
                 max_seq_length: int = 5000) -> TransformerClassifier:
    """
    创建Transformer分类模型的工厂函数
    
    Args:
        num_features: 输入特征维度
        num_classes: 分类类别数
        d_model: Transformer模型维度
        nhead: 多头注意力的头数
        num_encoder_layers: Transformer编码器层数
        dim_feedforward: 前馈网络维度
        dropout: dropout比率
        max_seq_length: 最大序列长度
        
    Returns:
        TransformerClassifier模型实例
    """
    model = TransformerClassifier(
        num_features=num_features,
        num_classes=num_classes,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_encoder_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        max_seq_length=max_seq_length
    )
    
    return model


if __name__ == "__main__":
    # 测试代码
    print("测试Transformer模型")
    print("=" * 50)
    
    # 模型参数
    batch_size = 16
    seq_len = 100
    num_features = 10
    num_classes = 5
    
    # 创建模型
    model = create_model(
        num_features=num_features,
        num_classes=num_classes,
        d_model=128,
        nhead=8,
        num_encoder_layers=4,
        dim_feedforward=512,
        dropout=0.1
    )
    
    # 打印模型结构
    print(model)
    print("\n" + "=" * 50)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    # 测试前向传播
    print("\n" + "=" * 50)
    print("测试前向传播")
    print("=" * 50)
    
    # 创建随机输入
    x = torch.randn(batch_size, seq_len, num_features)
    
    # 前向传播
    with torch.no_grad():
        output = model(x)
    
    print(f"输入shape: {x.shape}")
    print(f"输出shape: {output.shape}")
    print(f"输出范围: [{output.min().item():.4f}, {output.max().item():.4f}]")
    
    # 测试带padding mask的情况
    print("\n" + "=" * 50)
    print("测试带padding mask的前向传播")
    print("=" * 50)
    
    # 创建padding mask (前50个位置是有效的，后50个是padding)
    padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    padding_mask[:, 50:] = True
    
    with torch.no_grad():
        output_masked = model(x, src_key_padding_mask=padding_mask)
    
    print(f"带mask输出shape: {output_masked.shape}")
    print(f"带mask输出范围: [{output_masked.min().item():.4f}, {output_masked.max().item():.4f}]")
    
    print("\n模型测试完成！")

