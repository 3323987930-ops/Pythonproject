import numpy as np
import torch
import matplotlib as mpl
import matplotlib.pyplot as plt

A = torch.tensor([[1,2],[4,5]]).float()
torch.trace(A) # 矩阵的迹
A = torch.arange(1,5).reshape(2,2).float()
# torch.matrix_rank(A) # 矩阵的秩
A = torch.tensor([[1,2],[4,5]]).float()
torch.det(A) # 矩阵的行列式
A = torch.arange(1,5).reshape(2,2).float()
plt.plot(A[:,0],A[:,1],'o')
plt.show()

# 求逆矩阵 torch.inverse(A)
A = torch.tensor([[1.0,1],[3,1]])
B = torch.tensor([2.0,4])
torch.inverse(A)
torch.mm(A,torch.inverse(A))
torch.mv(torch.inverse(A),B)






