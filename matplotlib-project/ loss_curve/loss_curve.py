import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体（避免中文乱码）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 模拟训练过程数据
epochs = np.arange(1, 51)  # 50个epoch（1到50）
# 生成模拟的训练损失（带累积趋势的随机数，初始值10）
train_loss = np.random.randn(50).cumsum() + 10
# 生成模拟的验证损失（整体比训练损失高一些）
val_loss = np.random.randn(50).cumsum() + 12

# 创建画布
plt.figure(figsize=(10, 6))  # 10x6英寸的画布

# 绘制训练损失曲线
plt.plot(epochs, train_loss, label='训练损失')
# 绘制验证损失曲线（虚线样式）
plt.plot(epochs, val_loss, label='验证损失', linestyle='--')

# 添加轴标签
plt.xlabel('Epoch')  # x轴：训练周期
plt.ylabel('损失值')  # y轴：损失值

# 添加标题
plt.title('模型训练损失曲线')

# 显示图例（区分两条曲线）
plt.legend()

# 添加网格线（透明度0.3，避免干扰曲线）
plt.grid(alpha=0.3)

# 显示图形
plt.show()