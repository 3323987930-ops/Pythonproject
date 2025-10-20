import torch
import numpy as np
t1 = torch.tensor([1,2])
#     查看维度  查看形状
print(t1.ndim,t1.shape,t1.size())
# 1 torch.Size([2]) torch.Size([2])
print(len(t1),t1.numel())
# len()；返回拥有几个(N-1)维元素
# t1.numel()；返回拥有几个元素

# 用list的list创建二维数组
t2 = torch.tensor([[1,2],
                   [3,4]])
print(t2.ndim,t2.shape,t2.size())
# 2 torch.Size([2, 2]) torch.Size([2, 2])
print(len(t2),t2.numel()) # 2 4
# len函数返回结果代表t2有两个1维张量构成

# 零维张量
t1 = torch.tensor(1) # tensor 1
t2 = torch.tensor([1])
print(t1.ndim,t2.ndim,t1.shape,t2.shape)
# 0 1 torch.Size([]) torch.Size([1])
# 高维张量
a1 = np.array([[1,2,2],
               [3,4,4]])
a2 = np.array([[5,6,6],
               [7,8,8]])
# 由两个形状相同的二维数组创建一个三维的张量
t3 = torch.tensor([a1,a2])
print(t3,t3.ndim,t3.shape,len(t3),t3.numel())
#         3 torch.Size([2, 2, 3]):包含两个两行三列的矩阵 2 12

# 张量的形变
# .flatten():将任意维度张量转化为一维张量
t1 = torch.tensor([[1,2],
                   [3,4]])
print(t1.flatten())
# .reshape(,):任意变形
t2 = torch.tensor([1,2])
print(t2.reshape(2,1))
# 转化为二维张量
print(t2.reshape(1,2)) # tensor([[1, 2]]) 生成包含一个两个元素的二维张量
# 转化为三维张量
print(t2.reshape(1,1,2)) # tensor([[[1, 2]]])
