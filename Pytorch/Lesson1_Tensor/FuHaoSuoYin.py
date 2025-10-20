import numpy as np
import torch
# 一维张量索引
t1 = torch.arange(1,11)
print(t1[0],t1[0].item())
# tensor(1) 1
print(t1[1:8])
print(t1[1:8:2])
print(t1[1::2])
# 二维张量索引
t2 = torch.arange(1,10).reshape(3,3)
print(t2[0,1])
print(t2[0,[0,2]])
print(t2[[0,2],1])
print(t2[0,::2]) # 索引第一行，每隔两个取一个
# 三维张量的索引
t3 = torch.arange(1,28).reshape(3,3,3)
print(t3[1,1,1])
print(t3[1,::2,::2])



























