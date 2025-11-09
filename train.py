"""
模型训练模块
负责模型训练、验证、保存和评估
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm
import json
from typing import Dict, Tuple, List
import time

from transformer import create_model


class Trainer:
    """模型训练器"""
    
    def __init__(self,
                 model: nn.Module,
                 device: torch.device,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4):
        """
        Args:
            model: 要训练的模型
            device: 训练设备 (cpu/cuda)
            learning_rate: 学习率
            weight_decay: 权重衰减
        """
        self.model = model.to(device)
        self.device = device

        # 损失函数 - 使用label smoothing减少过拟合
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        # 优化器 - 提高学习率
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )

        # 学习率调度器 - 使用余弦退火 + warmup
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,  # 初始周期
            T_mult=2,  # 周期倍增因子
            eta_min=1e-6  # 最小学习率
        )

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        训练一个epoch

        Args:
            train_loader: 训练数据加载器

        Returns:
            平均损失和准确率
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training')
        for batch_data in pbar:
            # 支持两种数据格式: (sequences, labels) 或 (sequences, features, labels)
            if len(batch_data) == 3:
                sequences, features, labels = batch_data
                sequences = sequences.to(self.device)
                features = features.to(self.device)
                labels = labels.to(self.device)
            else:
                sequences, labels = batch_data
                sequences = sequences.to(self.device)
                labels = labels.to(self.device)
                features = None

            # 前向传播
            self.optimizer.zero_grad()
            if features is not None:
                outputs = self.model(sequences, features)
            else:
                outputs = self.model(sequences)
            loss = self.criterion(outputs, labels)

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        验证模型

        Args:
            val_loader: 验证数据加载器

        Returns:
            平均损失和准确率
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validation')
            for batch_data in pbar:
                # 支持两种数据格式: (sequences, labels) 或 (sequences, features, labels)
                if len(batch_data) == 3:
                    sequences, features, labels = batch_data
                    sequences = sequences.to(self.device)
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                else:
                    sequences, labels = batch_data
                    sequences = sequences.to(self.device)
                    labels = labels.to(self.device)
                    features = None

                # 前向传播
                if features is not None:
                    outputs = self.model(sequences, features)
                else:
                    outputs = self.model(sequences)
                loss = self.criterion(outputs, labels)

                # 统计
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                # 更新进度条
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100. * correct / total:.2f}%'
                })

        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def fit(self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            epochs: int,
            save_dir: str = 'checkpoints',
            early_stopping_patience: int = 15) -> Dict:
        """
        训练模型

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数
            save_dir: 模型保存目录
            early_stopping_patience: 早停耐心值

        Returns:
            训练历史
        """
        os.makedirs(save_dir, exist_ok=True)
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0

        print("=" * 70)
        print("开始训练")
        print("=" * 70)

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 70)

            start_time = time.time()

            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)

            # 验证
            val_loss, val_acc = self.validate(val_loader)

            # 更新学习率 (CosineAnnealingWarmRestarts每个epoch都更新)
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)

            epoch_time = time.time() - start_time

            # 打印统计信息
            print(f"\n训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.2f}%")
            print(f"验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.2f}%")
            print(f"学习率: {current_lr:.6f} | 用时: {epoch_time:.2f}秒")

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                patience_counter = 0
                self.save_model(os.path.join(save_dir, 'best_model.pth'))
                print(f"✓ 保存最佳模型 (验证损失: {val_loss:.4f})")
            else:
                patience_counter += 1
                print(f"⚠ 验证损失未改善 ({patience_counter}/{early_stopping_patience})")

            # 早停检查
            if patience_counter >= early_stopping_patience:
                print(f"\n早停触发! 验证损失已经 {early_stopping_patience} 轮未改善")
                break

            # 保存最新模型
            self.save_model(os.path.join(save_dir, 'latest_model.pth'))

        print("\n" + "=" * 70)
        print(f"训练完成! 最佳模型在第 {best_epoch} 轮，验证损失: {best_val_loss:.4f}")
        print("=" * 70)
        
        return self.history
    
    def save_model(self, path: str):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history
        }, path)
    
    def load_model(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']


def evaluate_model(model: nn.Module,
                   test_loader: DataLoader,
                   label_names: List[str],
                   device: torch.device,
                   save_dir: str = 'results') -> Dict:
    """
    评估模型性能
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        label_names: 标签名称列表
        device: 设备
        save_dir: 结果保存目录
        
    Returns:
        评估结果字典
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    all_preds = []
    all_labels = []
    
    print("\n" + "=" * 70)
    print("评估模型")
    print("=" * 70)
    
    with torch.no_grad():
        for batch_data in tqdm(test_loader, desc='Testing'):
            # 支持两种数据格式: (sequences, labels) 或 (sequences, features, labels)
            if len(batch_data) == 3:
                sequences, features, labels = batch_data
                sequences = sequences.to(device)
                features = features.to(device)
                labels = labels.to(device)
            else:
                sequences, labels = batch_data
                sequences = sequences.to(device)
                labels = labels.to(device)
                features = None

            if features is not None:
                outputs = model(sequences, features)
            else:
                outputs = model(sequences)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # 计算准确率
    accuracy = accuracy_score(all_labels, all_preds)
    
    # 生成分类报告
    report = classification_report(
        all_labels, all_preds,
        target_names=label_names,
        digits=4
    )
    
    print("\n分类报告:")
    print(report)
    
    # 保存分类报告
    with open(os.path.join(save_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    
    # 生成混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_names,
                yticklabels=label_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300)
    print(f"\n混淆矩阵已保存到: {os.path.join(save_dir, 'confusion_matrix.png')}")
    
    return {
        'accuracy': accuracy,
        'predictions': all_preds,
        'true_labels': all_labels,
        'confusion_matrix': cm
    }


def plot_training_history(history: Dict, save_dir: str = 'results'):
    """
    绘制训练历史曲线
    
    Args:
        history: 训练历史字典
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 损失曲线
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # 准确率曲线
    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['val_acc'], label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=300)
    print(f"训练历史曲线已保存到: {os.path.join(save_dir, 'training_history.png')}")

