import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体（确保中文正常显示）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 1. 模拟回归任务数据
# 生成50个从0到10的均匀分布数据点作为x
x = np.linspace(0, 10, 50)
# 真实值：y = sin(x)
y_true = np.sin(x)
# 预测值：在真实值基础上添加随机噪声（模拟模型预测误差）
# np.random.randn(50)*0.2：生成均值0、标准差0.2的噪声
y_pred = np.sin(x) + np.random.randn(50)*0.2


# 2. 可视化真实值与预测值
# 创建10x6英寸的画布
plt.figure(figsize=(10, 6))

# 绘制真实值曲线（蓝色折线）
plt.plot(x, y_true, label='真实值', color='blue')

# 绘制预测值散点（红色点）
plt.scatter(x, y_pred, label='预测值', color='red', s=15)  # s=15控制点的大小

# 添加坐标轴标签和标题
plt.xlabel('X')  # x轴：输入特征
plt.ylabel('Y')  # y轴：目标值
plt.title('真实值与预测值对比')  # 图表标题

# 显示图例（区分真实值和预测值）
plt.legend()

# 显示图形
plt.show()
