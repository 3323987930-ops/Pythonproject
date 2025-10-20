import numpy as np
import torch

t1 = torch.arange(1,7).reshape(2,3).float()
# 转置
torch.t(t1)
t1.t()
# 单位阵
torch.eye(3)
# 对角矩阵
t = torch.arange(5)
torch.diag(t)
torch.diag(t,1) # 对角线向上偏移一位
# 上三角矩阵
t1 = torch.arange(9).reshape(3,3)
torch.triu(t1)
torch.triu(t1,-1) # 上三角矩阵向左下偏移一位
# 下三角矩阵
torch.tril(t1)

# 矩阵的基本运算
t = torch.arange(1,4)
torch.dot(t,t) # 点积，对应位置相乘再相加
t1 = torch.arange(1,7).reshape(2,3).float()
t2 = torch.arange(1,10).reshape(3,3).float()
torch.mm(t1,t2) # 矩阵相乘
met = torch.arange(1,7).reshape(2,3).float()
vec = torch.arange(1,4)
torch.mv(met,vec) # 矩阵与向量相乘，先将向量转化为列向量然后在相乘
t3 = torch.arange(1,13).reshape(3,2,2)
t4 = torch.arange(1,19).reshape(3,2,3)
torch.bmm(t3,t4) # 批量矩阵相乘，三位张量的矩阵相乘
torch.addmm(t,t1,t2,beta=0,alpha=10) # alpha*(t1*t2)+t*beta
torch.addbmm(t,t1,t2)



