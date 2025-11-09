"""检查数据分布和统计信息"""
import numpy as np
from scipy.io import loadmat
import os

data_path = 'D:/毕设/长脉冲实验测试/code/Classify/data/3us'
files = [f for f in os.listdir(data_path) if f.endswith('.mat')][:10]

print('检查前10个文件的数据统计:')
print('=' * 80)

all_mins = []
all_maxs = []
all_means = []
all_stds = []

for f in files:
    file_path = os.path.join(data_path, f)
    data = loadmat(file_path)
    keys = [k for k in data.keys() if not k.startswith('__')]
    arr = data[keys[0]]
    
    # 提取x数据
    if arr.dtype.names and 'x' in arr.dtype.names:
        x_data = arr['x'][0, 0]
        if x_data.ndim == 2 and x_data.shape[0] == 1:
            x_data = x_data.flatten()
    else:
        x_data = arr
    
    all_mins.append(x_data.min())
    all_maxs.append(x_data.max())
    all_means.append(x_data.mean())
    all_stds.append(x_data.std())
    
    print(f'\n文件: {f}')
    print(f'  形状: {x_data.shape}')
    print(f'  最小值: {x_data.min():.6f}')
    print(f'  最大值: {x_data.max():.6f}')
    print(f'  均值: {x_data.mean():.6f}')
    print(f'  标准差: {x_data.std():.6f}')

print('\n' + '=' * 80)
print('总体统计:')
print(f'  最小值范围: [{min(all_mins):.6f}, {max(all_mins):.6f}]')
print(f'  最大值范围: [{min(all_maxs):.6f}, {max(all_maxs):.6f}]')
print(f'  均值范围: [{min(all_means):.6f}, {max(all_means):.6f}]')
print(f'  标准差范围: [{min(all_stds):.6f}, {max(all_stds):.6f}]')

# 检查不同类别
print('\n' + '=' * 80)
print('检查不同类别的数据:')
folders = ['3us', '4us', '5us', '6us', '7us', '8us', '9us', '10us']
for folder in folders:
    folder_path = f'D:/毕设/长脉冲实验测试/code/Classify/data/{folder}'
    if os.path.exists(folder_path):
        files = [f for f in os.listdir(folder_path) if f.endswith('.mat')][:3]
        if files:
            file_path = os.path.join(folder_path, files[0])
            data = loadmat(file_path)
            keys = [k for k in data.keys() if not k.startswith('__')]
            arr = data[keys[0]]
            
            if arr.dtype.names and 'x' in arr.dtype.names:
                x_data = arr['x'][0, 0]
                if x_data.ndim == 2 and x_data.shape[0] == 1:
                    x_data = x_data.flatten()
            else:
                x_data = arr
            
            print(f'\n{folder}: min={x_data.min():.6f}, max={x_data.max():.6f}, mean={x_data.mean():.6f}, std={x_data.std():.6f}')

