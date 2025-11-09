"""
主程序入口
一键启动预处理、特征工程、训练、测试和评估
"""

import torch
import os
import json
import pickle
import argparse
from datetime import datetime

from preprocessing import prepare_data, prepare_data_lazy, create_dataloaders
from transformer import create_model
from CNN import create_cnn_model
from train import Trainer, evaluate_model, plot_training_history
from classify import Classifier


def save_config(config: dict, save_path: str):
    """保存配置文件"""
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    print(f"配置已保存到: {save_path}")


def save_label_encoder(label_encoder, save_path: str):
    """保存标签编码器"""
    with open(save_path, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"标签编码器已保存到: {save_path}")


def main(args):
    """主函数"""
    
    print("\n" + "=" * 70)
    print("基于CNN的序列数据分类系统")
    print("=" * 70)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据路径: {args.data_root}")
    print(f"批次大小: {args.batch_size}")
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.learning_rate}")
    print(f"设备: {args.device}")
    print("=" * 70)
    
    # 创建保存目录
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)
    
    # ========== 步骤1: 数据预处理 ==========
    print("\n" + "=" * 70)
    print("步骤 1/5: 数据预处理")
    print("=" * 70)

    # 使用优化的延迟加载方式
    data_dict = prepare_data_lazy(
        data_root=args.data_root,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_seed,
        sample_size=1000  # 采样1000个文件来确定序列参数
    )
    
    # 创建数据加载器（使用多进程加速）
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dict,
        batch_size=args.batch_size,
        num_workers=4  # 使用4个工作进程加速数据加载
    )
    
    print(f"\n数据加载完成:")
    print(f"  训练集: {len(data_dict['train_dataset'])} 样本, {len(train_loader)} 批次")
    print(f"  验证集: {len(data_dict['val_dataset'])} 样本, {len(val_loader)} 批次")
    print(f"  测试集: {len(data_dict['test_dataset'])} 样本, {len(test_loader)} 批次")
    print(f"  类别数: {data_dict['num_classes']}")
    print(f"  序列长度: {data_dict['seq_length']}")
    print(f"  特征维度: {data_dict['num_features']}")
    
    # 保存标签编码器
    label_encoder_path = os.path.join(args.checkpoint_dir, 'label_encoder.pkl')
    save_label_encoder(data_dict['label_encoder'], label_encoder_path)
    
    # ========== 步骤2: 创建模型 ==========
    print("\n" + "=" * 70)
    print("步骤 2/5: 创建模型")
    print("=" * 70)

    device = torch.device(args.device)

    # 使用CNN模型
    model = create_cnn_model(
        num_features=data_dict['num_features'],
        num_classes=data_dict['num_classes'],
        feature_dim=18,  # 提取的统计特征维度
        base_channels=args.base_channels,
        dropout=args.dropout
    )

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n模型信息:")
    print(f"  模型类型: CNN (ResNet-based)")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")
    print(f"  基础通道数: {args.base_channels}")
    print(f"  Dropout: {args.dropout}")
    print(f"  特征维度: 18 (统计特征)")

    # 保存配置
    config = {
        'model_type': 'CNN',
        'num_features': data_dict['num_features'],
        'num_classes': data_dict['num_classes'],
        'seq_length': data_dict['seq_length'],
        'label_names': data_dict['label_names'],
        'label_encoder_path': label_encoder_path,
        'base_channels': args.base_channels,
        'feature_dim': 18,
        'dropout': args.dropout,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'total_params': total_params,
        'trainable_params': trainable_params
    }
    
    config_path = os.path.join(args.checkpoint_dir, 'config.json')
    save_config(config, config_path)
    
    # ========== 步骤3: 训练模型 ==========
    print("\n" + "=" * 70)
    print("步骤 3/5: 训练模型")
    print("=" * 70)
    
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        save_dir=args.checkpoint_dir
    )
    
    # 绘制训练历史
    plot_training_history(history, save_dir=args.result_dir)
    
    # ========== 步骤4: 加载最佳模型 ==========
    print("\n" + "=" * 70)
    print("步骤 4/5: 加载最佳模型")
    print("=" * 70)
    
    best_model_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
    trainer.load_model(best_model_path)
    print(f"已加载最佳模型: {best_model_path}")
    
    # ========== 步骤5: 评估模型 ==========
    print("\n" + "=" * 70)
    print("步骤 5/5: 评估模型")
    print("=" * 70)
    
    # 在训练集上评估
    print("\n【训练集评估】")
    train_results = evaluate_model(
        model=trainer.model,
        test_loader=train_loader,
        label_names=data_dict['label_names'],
        device=device,
        save_dir=os.path.join(args.result_dir, 'train_eval')
    )
    
    # 在测试集上评估
    print("\n【测试集评估】")
    test_results = evaluate_model(
        model=trainer.model,
        test_loader=test_loader,
        label_names=data_dict['label_names'],
        device=device,
        save_dir=os.path.join(args.result_dir, 'test_eval')
    )
    
    # ========== 总结 ==========
    print("\n" + "=" * 70)
    print("训练和评估完成!")
    print("=" * 70)
    print(f"训练集准确率: {train_results['accuracy']*100:.2f}%")
    print(f"测试集准确率: {test_results['accuracy']*100:.2f}%")
    print(f"\n模型保存位置: {args.checkpoint_dir}")
    print(f"结果保存位置: {args.result_dir}")
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # 保存最终结果摘要
    summary = {
        'train_accuracy': float(train_results['accuracy']),
        'test_accuracy': float(test_results['accuracy']),
        'num_classes': data_dict['num_classes'],
        'label_names': data_dict['label_names'],
        'total_samples': len(data_dict['train_dataset']) + len(data_dict['val_dataset']) + len(data_dict['test_dataset']),
        'train_samples': len(data_dict['train_dataset']),
        'val_samples': len(data_dict['val_dataset']),
        'test_samples': len(data_dict['test_dataset']),
        'model_params': total_params,
        'epochs_trained': args.epochs,
        'best_model_path': best_model_path,
        'config_path': config_path
    }
    
    summary_path = os.path.join(args.result_dir, 'summary.json')
    save_config(summary, summary_path)
    
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='基于Transformer的序列数据分类系统')
    
    # 数据参数
    parser.add_argument('--data_root', type=str,
                        default=r'D:\毕设\长脉冲实验测试\code\Classify\data',
                        help='数据根目录路径')
    parser.add_argument('--test_size', type=float, default=0.1,
                        help='测试集比例')
    parser.add_argument('--val_size', type=float, default=0.1,
                        help='验证集比例')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='随机种子')
    
    # 模型参数
    parser.add_argument('--base_channels', type=int, default=64,
                        help='CNN基础通道数')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout比率')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='权重衰减')
    
    # 其他参数
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='训练设备 (cpu/cuda)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='模型保存目录')
    parser.add_argument('--result_dir', type=str, default='results',
                        help='结果保存目录')
    
    args = parser.parse_args()
    
    # 运行主程序
    try:
        summary = main(args)
        print("\n程序执行成功!")
    except Exception as e:
        print(f"\n程序执行失败: {str(e)}")
        import traceback
        traceback.print_exc()

