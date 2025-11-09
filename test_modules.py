"""
模块测试脚本
用于验证所有模块是否能正常导入和基本功能是否正常
"""

import sys
import torch
import numpy as np

def test_imports():
    """测试所有模块导入"""
    print("=" * 70)
    print("测试模块导入")
    print("=" * 70)
    
    try:
        import preprocessing
        print("✓ preprocessing 模块导入成功")
    except Exception as e:
        print(f"✗ preprocessing 模块导入失败: {e}")
        return False
    
    try:
        import transformer
        print("✓ transformer 模块导入成功")
    except Exception as e:
        print(f"✗ transformer 模块导入失败: {e}")
        return False
    
    try:
        import train
        print("✓ train 模块导入成功")
    except Exception as e:
        print(f"✗ train 模块导入失败: {e}")
        return False
    
    try:
        import classify
        print("✓ classify 模块导入成功")
    except Exception as e:
        print(f"✗ classify 模块导入失败: {e}")
        return False
    
    return True


def test_transformer_model():
    """测试Transformer模型创建和前向传播"""
    print("\n" + "=" * 70)
    print("测试Transformer模型")
    print("=" * 70)
    
    try:
        from transformer import create_model
        
        # 创建一个小模型
        model = create_model(
            num_features=10,
            num_classes=5,
            d_model=64,
            nhead=4,
            num_encoder_layers=2,
            dim_feedforward=128,
            dropout=0.1
        )
        
        print(f"✓ 模型创建成功")
        
        # 测试前向传播
        batch_size = 4
        seq_len = 50
        num_features = 10
        
        x = torch.randn(batch_size, seq_len, num_features)
        
        with torch.no_grad():
            output = model(x)
        
        assert output.shape == (batch_size, 5), f"输出形状错误: {output.shape}"
        print(f"✓ 前向传播成功，输出形状: {output.shape}")
        
        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✓ 模型参数量: {total_params:,}")
        
        return True
        
    except Exception as e:
        print(f"✗ Transformer模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataset():
    """测试数据集类"""
    print("\n" + "=" * 70)
    print("测试数据集类")
    print("=" * 70)
    
    try:
        from preprocessing import SequenceDataset
        
        # 创建模拟数据
        num_samples = 100
        seq_length = 50
        num_features = 10
        num_classes = 5
        
        sequences = np.random.randn(num_samples, seq_length, num_features)
        labels = np.random.randint(0, num_classes, num_samples)
        
        dataset = SequenceDataset(sequences, labels)
        
        print(f"✓ 数据集创建成功，样本数: {len(dataset)}")
        
        # 测试获取单个样本
        seq, label = dataset[0]
        assert seq.shape == (seq_length, num_features), f"序列形状错误: {seq.shape}"
        assert isinstance(label, torch.Tensor), "标签类型错误"
        
        print(f"✓ 数据集索引成功，序列形状: {seq.shape}, 标签类型: {type(label)}")
        
        return True
        
    except Exception as e:
        print(f"✗ 数据集测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_trainer():
    """测试训练器"""
    print("\n" + "=" * 70)
    print("测试训练器")
    print("=" * 70)
    
    try:
        from transformer import create_model
        from train import Trainer
        from preprocessing import SequenceDataset
        from torch.utils.data import DataLoader
        
        # 创建模拟数据
        num_samples = 50
        seq_length = 30
        num_features = 5
        num_classes = 3
        
        sequences = np.random.randn(num_samples, seq_length, num_features)
        labels = np.random.randint(0, num_classes, num_samples)
        
        dataset = SequenceDataset(sequences, labels)
        dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
        
        # 创建模型
        model = create_model(
            num_features=num_features,
            num_classes=num_classes,
            d_model=32,
            nhead=2,
            num_encoder_layers=1,
            dim_feedforward=64
        )
        
        # 创建训练器
        device = torch.device('cpu')
        trainer = Trainer(model, device, learning_rate=1e-3)
        
        print(f"✓ 训练器创建成功")
        
        # 测试一个训练步骤
        loss, acc = trainer.train_epoch(dataloader)
        print(f"✓ 训练一个epoch成功，损失: {loss:.4f}, 准确率: {acc:.2f}%")
        
        # 测试验证
        val_loss, val_acc = trainer.validate(dataloader)
        print(f"✓ 验证成功，损失: {val_loss:.4f}, 准确率: {val_acc:.2f}%")
        
        return True
        
    except Exception as e:
        print(f"✗ 训练器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_dependencies():
    """检查依赖包"""
    print("\n" + "=" * 70)
    print("检查依赖包")
    print("=" * 70)
    
    dependencies = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'scipy': 'SciPy',
        'sklearn': 'scikit-learn',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'tqdm': 'tqdm',
        'h5py': 'h5py'
    }
    
    all_installed = True
    
    for module, name in dependencies.items():
        try:
            __import__(module)
            print(f"✓ {name} 已安装")
        except ImportError:
            print(f"✗ {name} 未安装")
            all_installed = False
    
    if not all_installed:
        print("\n请运行以下命令安装缺失的依赖:")
        print("pip install -r requirements.txt")
    
    return all_installed


def main():
    """主测试函数"""
    print("\n" + "=" * 70)
    print("开始测试所有模块")
    print("=" * 70)
    
    results = []
    
    # 检查依赖
    results.append(("依赖检查", check_dependencies()))
    
    # 测试导入
    results.append(("模块导入", test_imports()))
    
    # 测试Transformer模型
    results.append(("Transformer模型", test_transformer_model()))
    
    # 测试数据集
    results.append(("数据集", test_dataset()))
    
    # 测试训练器
    results.append(("训练器", test_trainer()))
    
    # 总结
    print("\n" + "=" * 70)
    print("测试总结")
    print("=" * 70)
    
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name:20s}: {status}")
    
    all_passed = all(result for _, result in results)
    
    print("\n" + "=" * 70)
    if all_passed:
        print("所有测试通过! 项目已准备就绪。")
        print("你可以运行 'python main.py' 开始训练模型。")
    else:
        print("部分测试失败，请检查错误信息并修复问题。")
    print("=" * 70)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

