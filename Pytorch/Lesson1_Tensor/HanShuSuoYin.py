import numpy as np
import torch

t1 = torch.arange(1,11)
indices = torch.tensor([1,2])
torch.index_select(t1,0,indices) # 索引值为indices的元素：tensor([2,3])
# 第二个参数实际上代表的是索引的维度，0:行

t2 = torch.arange(12).reshape(4,3)
indices = torch.tensor([1,2])
torch.index_select(t2,0,indices) # 0:行 ，1：列;相当于分别对torch.Size([4, 3])的4，3操作
torch.index_select(t2,1,indices)

# .view()，该方法返回一个类似视图的效果，该结果与原张量对象共享一块数据存储空间
t = torch.arange(6).reshape(2,3)
te = t.view(3,2) # 数据相同，形状不同的试图
t[0]=1 # 第一行全为1
te

# 张量的切分操作
# .chunk()能够按照某维度，对张量进行均匀切分，并且返回结果是原张量的视图
t2 = torch.arange(12).reshape(4,3)
tc = torch.chunk(t2,4,dim=0) # 在第0个维度上，进行四等分
print(tc)
# (tensor([[0, 1, 2]]),# 每一个都是二维张量
#  tensor([[3, 4, 5]]),
#  tensor([[6, 7, 8]]),
#  tensor([[ 9, 10, 11]]))返回的是一个元组
print(tc[0]) # tensor([[0, 1, 2]])
print(tc[0][0]) # tensor([0, 1, 2])
tc[0][0][0]=1 # 改值
print(tc)
# (tensor([[1, 1, 2]]),# 每一个都是二维张量
#  tensor([[3, 4, 5]]),
#  tensor([[6, 7, 8]]),
#  tensor([[ 9, 10, 11]]))返回的是一个元组
print(t2)
# tensor([[ 1,  1,  2],
#         [ 3,  4,  5],
#         [ 6,  7,  8],
#         [ 9, 10, 11]])

# .split(),返回结果也是试图
t2 = torch.arange(12).reshape(4,3)
torch.split(t2,2,0) # 按0：行，2等分
torch.split(t2,[1,3],0) # 按0：行,按照1:3切分 相加等于行数
ts = torch.split(t2,[1,2],1)
# (tensor([[0],
#         [3],
#         [6],
#         [9]]), tensor([[ 1,  2],
#         [ 4,  5],
#         [ 7,  8],
#         [10, 11]]))
ts[0][0]=1 # 改值
print(ts)
# (tensor([[1],
#         [3],
#         [6],
#         [9]]), tensor([[ 1,  2],
#         [ 4,  5],
#         [ 7,  8],
#         [10, 11]]))
print(t2)
# tensor([[ 1,  1,  2],
#         [ 3,  4,  5],
#         [ 6,  7,  8],
#         [ 9, 10, 11]])

# 张量的合并操作
# .cat()
a = torch.zeros(2,3)
b = torch.ones(2,3)
c = torch.zeros(3,3)
d = torch.cat([a,b]) # 默认按行拼接,0
# tensor([[0., 0., 0.],
#         [0., 0., 0.],
#         [1., 1., 1.],
#         [1., 1., 1.]])
torch.cat([a,b],1)
# torch.cat([a,c],1) # 形状不匹配，报错

# 堆叠函数：stack：不是将元素拆分重装，而是简单的讲各参与堆叠的对象分装到一个更高的维度的张量里
a = torch.zeros(2,3)
b = torch.ones(2,3)
c = torch.zeros(3,3)
torch.stack([a,b])
# tensor([[[0., 0., 0.],
#          [0., 0., 0.]],
#
#         [[1., 1., 1.],
#          [1., 1., 1.]]])
# 必须保证堆叠的两个二维张量的形状一样
# torch.stack([a,c]) 会报错









