"""
分类预测模块
负责使用训练好的模型对单个文件进行分类预测
"""

import torch
import numpy as np
import pickle
import os
from typing import Tuple, Dict
import json

from preprocessing import load_mat_file, feature_engineering
from transformer import create_model


class Classifier:
    """分类器类"""
    
    def __init__(self, 
                 model_path: str,
                 config_path: str,
                 device: str = 'cpu'):
        """
        初始化分类器
        
        Args:
            model_path: 模型权重文件路径
            config_path: 配置文件路径（包含模型参数和标签编码器）
            device: 运行设备 ('cpu' 或 'cuda')
        """
        self.device = torch.device(device)
        
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        
        # 加载标签编码器
        with open(self.config['label_encoder_path'], 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        # 创建模型
        self.model = create_model(
            num_features=self.config['num_features'],
            num_classes=self.config['num_classes'],
            d_model=self.config.get('d_model', 128),
            nhead=self.config.get('nhead', 8),
            num_encoder_layers=self.config.get('num_encoder_layers', 4),
            dim_feedforward=self.config.get('dim_feedforward', 512),
            dropout=self.config.get('dropout', 0.1),
            max_seq_length=self.config.get('max_seq_length', 5000)
        )
        
        # 加载模型权重
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"模型加载成功!")
        print(f"设备: {self.device}")
        print(f"类别数: {self.config['num_classes']}")
        print(f"类别名称: {self.config['label_names']}")
    
    def preprocess_sequence(self, sequence: np.ndarray) -> torch.Tensor:
        """
        预处理单个序列
        
        Args:
            sequence: 原始序列数据
            
        Returns:
            预处理后的tensor
        """
        # 应用特征工程（如果有）
        sequence = feature_engineering([sequence])[0]
        
        # 确保是2D数组
        if sequence.ndim == 1:
            sequence = sequence.reshape(-1, 1)
        
        # 标准化到固定长度
        target_length = self.config['seq_length']
        num_features = self.config['num_features']
        
        normalized = np.zeros((target_length, num_features))
        seq_len = min(sequence.shape[0], target_length)
        normalized[:seq_len, :] = sequence[:seq_len, :]
        
        # 转换为tensor
        tensor = torch.FloatTensor(normalized).unsqueeze(0)  # 添加batch维度
        
        return tensor
    
    def predict(self, file_path: str, return_probabilities: bool = False) -> Dict:
        """
        对单个文件进行分类预测
        
        Args:
            file_path: .mat文件路径
            return_probabilities: 是否返回各类别的概率
            
        Returns:
            预测结果字典，包含预测标签和（可选的）概率
        """
        # 加载数据
        try:
            sequence = load_mat_file(file_path)
        except Exception as e:
            raise ValueError(f"加载文件失败: {str(e)}")
        
        # 预处理
        input_tensor = self.preprocess_sequence(sequence).to(self.device)
        
        # 预测
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_idx = outputs.argmax(dim=1).item()
            confidence = probabilities[0, predicted_idx].item()
        
        # 解码标签
        predicted_label = self.label_encoder.inverse_transform([predicted_idx])[0]
        
        result = {
            'file_path': file_path,
            'predicted_label': predicted_label,
            'predicted_index': predicted_idx,
            'confidence': confidence
        }
        
        if return_probabilities:
            probs_dict = {}
            for i, label in enumerate(self.config['label_names']):
                probs_dict[label] = probabilities[0, i].item()
            result['probabilities'] = probs_dict
        
        return result
    
    def predict_batch(self, file_paths: list, return_probabilities: bool = False) -> list:
        """
        批量预测多个文件
        
        Args:
            file_paths: 文件路径列表
            return_probabilities: 是否返回各类别的概率
            
        Returns:
            预测结果列表
        """
        results = []
        
        for file_path in file_paths:
            try:
                result = self.predict(file_path, return_probabilities)
                results.append(result)
            except Exception as e:
                print(f"预测文件 {file_path} 时出错: {str(e)}")
                results.append({
                    'file_path': file_path,
                    'error': str(e)
                })
        
        return results


def classify_file(file_path: str,
                  model_path: str = 'checkpoints/best_model.pth',
                  config_path: str = 'checkpoints/config.json',
                  device: str = 'cpu',
                  verbose: bool = True) -> str:
    """
    对单个文件进行分类的便捷函数
    
    Args:
        file_path: 要分类的.mat文件路径
        model_path: 模型权重文件路径
        config_path: 配置文件路径
        device: 运行设备
        verbose: 是否打印详细信息
        
    Returns:
        预测的标签名称
    """
    # 创建分类器
    classifier = Classifier(model_path, config_path, device)
    
    # 预测
    result = classifier.predict(file_path, return_probabilities=True)
    
    if verbose:
        print("\n" + "=" * 70)
        print("分类结果")
        print("=" * 70)
        print(f"文件: {file_path}")
        print(f"预测标签: {result['predicted_label']}")
        print(f"置信度: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        
        if 'probabilities' in result:
            print("\n各类别概率:")
            for label, prob in result['probabilities'].items():
                bar = '█' * int(prob * 50)
                print(f"  {label:20s}: {prob:.4f} {bar}")
        print("=" * 70)
    
    return result['predicted_label']


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) > 1:
        # 从命令行参数获取文件路径
        file_path = sys.argv[1]
    else:
        # 使用默认测试文件路径
        file_path = r"C:\Users\hcy\Desktop\毕设\长脉冲实验测试\不同脉冲宽度非线性相位\test_file.mat"
        print(f"使用默认测试文件: {file_path}")
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"错误: 文件不存在: {file_path}")
        sys.exit(1)
    
    # 分类
    try:
        predicted_label = classify_file(
            file_path=file_path,
            model_path='checkpoints/best_model.pth',
            config_path='checkpoints/config.json',
            device='cpu',
            verbose=True
        )
        
        print(f"\n最终预测: {predicted_label}")
        
    except Exception as e:
        print(f"分类失败: {str(e)}")
        import traceback
        traceback.print_exc()

