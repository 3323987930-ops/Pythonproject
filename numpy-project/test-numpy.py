import numpy as np
# 创建2D数组（矩阵）- 类似图像的像素矩阵
# arr = np.array([[1, 2, 3], [4, 5, 6]])
# print(arr.shape)  # (2, 3) - 2行3列
# print(arr.dtype)  # int64
# print(arr.ndim)   # 2
#
# # 全零数组（常用作初始化偏置）
# zeros = np.zeros((3, 3))  # 3x3的零矩阵
# # 随机数组（常用作初始化权重）
# random_weights = np.random.randn(2, 4)  # 2x4的正态分布随机数
# # 单位矩阵（有时用作初始化）
# identity = np.eye(5)  # 5x5单位矩阵
# print(zeros)
# print(random_weights)
# print(identity)

# arr = np.arange(12).reshape(3, 4)  # 3x4数组
# # 取特定元素
# print(arr)
# print(arr[1, 2])  # 第2行第3列（索引从0开始）
# # 切片（取子数组）
# print(arr[:, 1:3])  # 所有行，第2-3列
# print(arr[1:, :])   # 从第2行开始的所有行

# 例：给矩阵每行加一个向量
# matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
# vector = np.array([10, 20, 30])
# result = matrix + vector  # 自动广播vector到与matrix同形状
# # 结果: [[11, 22, 33], [14, 25, 36], [17, 28, 29]]
# print(result)
# # 生成新列表，每个元素在原列表基础上加1
#
# new_array = [x + 1 for x in vector]
# # 结果：new_array = [2,3,4,5,6]
# print(new_array)

# 矩阵乘法（用 @ 或 np.matmul）
# A = np.array([[1, 2], [3, 4]])
# B = np.array([[5, 6], [7, 8]])
# C = A @ B  # 等价于 np.matmul(A, B)
# print(C)
# print()
# # 元素级乘法
# D = A * B  # 对应位置元素相乘
# print(D)
# print()
# # 转置（常用作权重矩阵调整）
# A_T = A.T  # 矩阵转置
# print(A_T)
# print(A.T)

# 激活函数相关
# x = np.array([-1, 0, 1])
# sigmoid = 1 / (1 + np.exp(-x))  # Sigmoid激活函数
# relu = np.maximum(0, x)         # ReLU激活函数
#
# # 损失函数相关
# y_pred = np.array([0.8, 0.2])
# y_true = np.array([1, 0])
# mse = np.mean((y_pred - y_true) ** 2)  # 均方误差
# cross_entropy = -np.sum(y_true * np.log(y_pred))  # 交叉熵
# print(mse)
# print(cross_entropy)

# 例：计算批量数据的均值
# batch_data = np.random.randn(5, 5, 5)  # 100个28x28的图像
#
# # 计算每个样本的均值（沿H和W轴）
# sample_means = np.mean(batch_data, axis=(1, 2))
# print(sample_means)
# # 计算所有样本的总均值
# total_mean = np.mean(batch_data)
# print(total_mean)

# 改变形状（不改变数据）
arr = np.arange(12)
reshaped = arr.reshape(3, 4)  # 3x4矩阵
print(reshaped)
# 展平数组（常用于全连接层输入）
flattened = reshaped.flatten()  # 一维数组 [0,1,...,11]
print(flattened)
# 增加维度（如给单样本增加批量维度）
with_batch_dim = np.expand_dims(flattened, axis=0)  # shape (1, 12)
print(with_batch_dim)

