import torch
import numpy as np
# 创建张量
t = torch.tensor([1,2]) # 列表 torch.int64(默认)
a = torch.tensor((1,2)) # 元组 torch.int64
a1 = np.array((1,2)) # 数组
t1 = torch.tensor(a1) # tensor([1, 2], torch.int32
# 类型
t = torch.tensor(np.array([1.1,2.2])) # torch.float64,继承内部数据类型
t1 = torch.tensor([1.1,2.2]) # torch.float32(默认)
t2 = torch.tensor([True,False]) # torch.bool
a = torch.tensor(1+2j) # torch.complex64
# 类型转化
t1 = torch.tensor([1.1,2.2],dtype = torch.int16)
# tensor([1,2])
t2 = torch.tensor([1.1,2])
# tensor([1.1000,2.0000]) torch.float32
t3 = torch.tensor([True,False,2.0])
# tensor([1.,0., 2.])
t = torch.tensor([1,2])
print(t1,t2,t3)
print(t.int(),t.float(),t.double(),t.short()) # t.short():torch.int16
print(t.dtype) # torch.int64