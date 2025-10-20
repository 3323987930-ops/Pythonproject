import numpy as np
import torch
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

x = np.arange(-1,3,0.05)
y = np.arange(-1,3,0.05)
a,b = np.meshgrid(x,y) # 使用meshgrid函数将一维数组 x 和 y 转换为二维网格
SSE = (2-a-b)**2+(4-3*a-b)**2 # 目标函数
fig = plt.figure()
ax = plt.axes(projection='3d') # 创建 3D 坐标轴对象，指定projection='3d'表示要绘制 3D 图形
ax.plot_surface(a,b,SSE,cmap='rainbow') # 绘制 3D 曲面图
ax.contour(a,b,SSE,zdir='z',offset=0,cmap="rainbow") # 绘制等高线图，并将其投影到 z=0 的平面上
plt.show()
# 第一次迭代
a = torch.tensor(0.,requires_grad=True)
b = torch.tensor(0.,requires_grad=True)
s0= torch.pow((2-a-b),2)+torch.pow((4-3*a-b),2)
s0.backward()
print(a.grad) # tensor(-28.)
print(b.grad) # tensor(-12.)

x = np.arange(-30,30,0.1)
y = (12/28)*x
plt.plot(x,y,'-')
plt.plot(0,0,'ro')
plt.plot(-28,-12,'ro')
plt.show()
# 原点和（-28，-12）这个点之间连成直线的方向，就是能够使得sse变化最快的方向
# 并且朝向（-28，-12）方向就是是的sse增加最快的方向，反方向则是令sse减少最快的方向

# 第二次迭代
a = torch.tensor(0.28,requires_grad=True)
b = torch.tensor(0.12,requires_grad=True)
s1= torch.pow((2-a-b),2)+torch.pow((4-3*a-b),2)
s1.backward()
print(a.grad) # tensor(-21.4400)
print(b.grad) # tensor(-9.2800)


