import pandas as pd
import numpy as np
import torch

# 加载数据
df = pd.read_csv('ml_data.csv')
print("原始数据框：")
print(df)
print("原始数据类型：", type(df), "\n")

# 假设已完成数据集拆分（此处简化，直接使用全部数据作为训练集）
train_df = df

# 1. 转换为NumPy数组（深度学习框架通用输入）
# 提取特征矩阵（删除标签列）
X_train = train_df.drop('label', axis=1).values
# 提取标签向量（仅保留标签列）
y_train = train_df['label'].values

print("===== 转换为NumPy数组 =====")
print("特征矩阵 X_train：")
print(X_train)
print("X_train 数据类型：", type(X_train), " 形状：", X_train.shape)

print("\n标签向量 y_train：")
print(y_train)
print("y_train 数据类型：", type(y_train), " 形状：", y_train.shape, "\n")

# 2. 转换为PyTorch张量
X_tensor = torch.tensor(X_train, dtype=torch.float32)
y_tensor = torch.tensor(y_train, dtype=torch.long)  # 标签通常用长整数类型

print("===== 转换为PyTorch张量 =====")
print("特征张量 X_tensor：")
print(X_tensor)
print("X_tensor 数据类型：", type(X_tensor), " 形状：", X_tensor.shape, " 元素类型：", X_tensor.dtype)

print("\n标签张量 y_tensor：")
print(y_tensor)
print("y_tensor 数据类型：", type(y_tensor), " 形状：", y_tensor.shape, " 元素类型：", y_tensor.dtype)
