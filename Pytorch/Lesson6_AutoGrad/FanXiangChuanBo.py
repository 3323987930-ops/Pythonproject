import numpy as np
import torch

x = torch.tensor(1.,requires_grad=True)
y = x**2
z = y + 1 # y,z均可微分
print(x.grad)
print(z.grad_fn)
print(z.backward()) # 反向传播，一张张量计算图中只能反向传播一次，默认情况下，中间节点的梯度不会保存
print(x)
print(x.grad) # tensor(2.),当x=1时，x这个点的导数值（梯度值）

x = torch.tensor(1.,requires_grad=True)
y = x**2
y.retain_grad()
z = y**2
z.backward()
print(y.grad) # tensor(2.)
print(x.grad) # tensor(4.)

# with torch.no_grad():屏蔽了计算图的追踪记录
x = torch.tensor(1.,requires_grad=True)
y = x**2
with torch.no_grad():
    z = y ** 2 # z不可微
print(z.requires_grad) # False

# .detach(),创建一个不可导的相同张良
x = torch.tensor(1.,requires_grad=True)
y = x**2
y1 = y.detach()
z = y1**2
print(z.requires_grad) # False

# .is_leaf 识别叶节点,对于任何一个新创建的张量，都可以是叶节点，这些节点距离真正的叶节点，只差一个requires_grad属性调整
print(torch.tensor([1]).is_leaf)
print(y1.is_leaf)

