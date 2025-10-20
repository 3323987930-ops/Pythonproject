import numpy as np
import torch

# 回溯机制
# grad_fn:存储Tensor微分函数
x = torch.tensor(1.,requires_grad=True)
y = x**2
print(y) # tensor(1., grad_fn=<PowBackward0>)
print(y.grad_fn) # <PowBackward0 object at 0x0000020CDFEF86D0>
print(x.grad_fn) # None
z = y + 1 # y,z均可微分
