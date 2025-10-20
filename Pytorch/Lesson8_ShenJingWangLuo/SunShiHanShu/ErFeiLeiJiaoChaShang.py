import time

import torch
from torch.nn import MSELoss  # 导入类
#loss=-(y*ln(sigma)+(1-y)*ln(1-sigma))
#y-->真实标签
#sigma-->sigmoid(z)
#z=Xw  #X是特征张量 w是权重向量
#m 样本量

m=3*pow(10,3)#3000
torch.random.manual_seed(420)
X=torch.randn((m,4),dtype=torch.float32)
w=torch.rand((4,1),dtype=torch.float32)
y=torch.randint(low=0,high=2,size=(m,1),dtype=torch.float32)

zhat=torch.mm(X,w)
sigma=torch.sigmoid(zhat)
start=time.time()#捕获现在的时间
#loss1=-(y*torch.log(sigma))+(1-y)*torch.log(1-sigma))#输出的是单个的损失
#loss2=-sum((y*torch.log(sigma))+(1-y))*torch.log(1-sigma))#整体3000个样本的损失，输出为一个数
loss3=-(1/m)*torch.sum((y*torch.log(sigma))+(1-y)*torch.log(1-sigma))#所有样本的平均损失
now=time.time()#现在时间，以秒计
print(loss3)
print(now-start)