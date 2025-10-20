import numpy as np
import torch
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

A = torch.arange(1,5).reshape(2,2).float()
plt.plot(A[:,0],A[:,1],'o')
plt.show()

x = np.arange(-1,3,0.05)
y = np.arange(-1,3,0.05)
a,b = np.meshgrid(x,y) # 使用meshgrid函数将一维数组 x 和 y 转换为二维网格
SSE = (2-a-b)**2+(4-3*a-b)**2 # 目标函数
fig = plt.figure()
ax = plt.axes(projection='3d') # 创建 3D 坐标轴对象，指定projection='3d'表示要绘制 3D 图形
ax.plot_surface(a,b,SSE,cmap='rainbow') # 绘制 3D 曲面图
ax.contour(a,b,SSE,zdir='z',offset=0,cmap="rainbow") # 绘制等高线图，并将其投影到 z=0 的平面上
plt.show()

# 最小二乘法也是基于偏导函数取值为0联立的方法

