import torch
from torch.nn import MSELoss  # 导入类

yhat = torch.randn(size=(50,), dtype=torch.float32)
y = torch.randn(size=(50,), dtype=torch.float32)

criterion = MSELoss()  # 实例化一个类
loss = criterion(yhat, y)
loss  # 没有设置随机数种子，所以每次运行的数字都会不一致

# 在MSELoss中有重要的参数，reduction
# 当reduction = "mean" (默认也是mean)，则输出MSE
# 当reduction = "sum"，则输出SSE
criterion = MSELoss(reduction="mean")  # 实例化
criterion(yhat, y)
criterion = MSELoss(reduction="sum")
criterion(yhat, y)