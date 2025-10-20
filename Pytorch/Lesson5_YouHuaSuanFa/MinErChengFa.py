import numpy as np
import torch
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

X = torch.tensor([[1.,1.],
                  [3.,1.]])
Y = torch.tensor([[2.],
                  [4.]])
w = torch.mm(torch.mm(torch.inverse(torch.mm(X.t(),X)),X.t()),Y)
print(w)
# print(torch.linalg.lstsq(Y,X))
# torch.return_types.linalg_lstsq(
# solution=tensor([[0.7000, 0.3000]])  solution：最小二乘解 w
# residuals=tensor([])                 residuals：残差平方和
# rank=tensor(1)                       rank：矩阵 X 的秩
# singular_values=tensor([]))          singular_values：X 的奇异值

# 求范数
t = torch.tensor([-1.,2.])
torch.linalg.norm(t) # l2范数：元素的平方和开平方
torch.sqrt(torch.tensor(5.))
torch.linalg.norm(t,1) # l1范数：各个分量绝对值的和

# 反向验证导数为零b
# autograd 模块
# a = torch.tensor(1.,requires_grad=True)
# a.requires_grad = False # 修改可微分性

a = torch.tensor(1.,requires_grad=True)
b = torch.tensor(1.,requires_grad=True)
sse = torch.pow((2-a-b),2)+torch.pow((4-3*a-b),2)

print(torch.autograd.grad(sse,[a,b])) # torch.autograd.grad(y,x)求导数
