import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体，确保中文正常显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 1. 可视化特征分布（直方图）
# 生成1000个符合标准正态分布的随机数（均值为0，标准差为1）
data = np.random.normal(0, 1, 1000)

# 创建画布，设置大小为8x5英寸
plt.figure(figsize=(8, 5))

# 绘制直方图
# bins=30：将数据分成30个区间（柱子数量）
# alpha=0.7：设置柱子透明度为0.7（值越小越透明）
plt.hist(data, bins=30, alpha=0.7)

# 添加x轴标签
plt.xlabel('特征值')
# 添加y轴标签
plt.ylabel('频数')  # 每个区间内的数据个数
# 添加标题
plt.title('特征值分布直方图')

# 显示图形
plt.show()

# 2. 特征相关性可视化（散点图）
# 生成100个0-1之间的随机数作为特征X
x = np.random.rand(100)
# 生成特征Y：与X呈近似线性关系（y=2x + 随机噪声）
# np.random.randn(100)*0.1：添加均值为0、标准差为0.1的噪声
y = 2 * x + np.random.randn(100) * 0.1

# 创建新的画布（避免与上一个图重叠）
plt.figure(figsize=(8, 5))

# 绘制散点图
# s=10：每个点的大小为10（数值越大点越大）
# alpha=0.6：点的透明度为0.6
plt.scatter(x, y, s=10, alpha=0.6)

# 添加x轴标签
plt.xlabel('特征X')
# 添加y轴标签
plt.ylabel('特征Y')
# 添加标题
plt.title('特征相关性散点图')

# 显示图形
plt.show()
