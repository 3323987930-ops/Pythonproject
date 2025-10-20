import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体（确保中文正常显示）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 1. 模拟训练数据
epochs = np.arange(1, 51)  # 50个训练周期
train_loss = np.random.randn(50).cumsum() + 10  # 训练损失（逐渐下降）
val_loss = np.random.randn(50).cumsum() + 12     # 验证损失
val_acc = 1 - val_loss/20  # 模拟验证准确率（基于损失转换）
train_acc = 1 - train_loss/20  # 模拟训练准确率


# 2. 创建2行2列的子图布局
# fig：画布对象，axes：2x2的子图数组（axes[i,j]表示第i行第j列的子图）
fig, axes = plt.subplots(2, 2, figsize=(12, 10))  # 画布大小12x10英寸


# 3. 第一个子图（第0行第0列）：训练损失
axes[0, 0].plot(epochs, train_loss, color='blue')  # 绘制折线图
axes[0, 0].set_title('训练损失')  # 设置子图标题
axes[0, 0].set_xlabel('Epoch')    # x轴标签
axes[0, 0].set_ylabel('损失值')   # y轴标签
axes[0, 0].grid(alpha=0.3)        # 添加网格线


# 4. 第二个子图（第0行第1列）：验证准确率
axes[0, 1].plot(epochs, val_acc, color='green')  # 绿色折线
axes[0, 1].set_title('验证准确率')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('准确率')
axes[0, 1].grid(alpha=0.3)


# 5. 第三个子图（第1行第0列）：训练准确率
axes[1, 0].plot(epochs, train_acc, color='orange')  # 橙色折线
axes[1, 0].set_title('训练准确率')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('准确率')
axes[1, 0].grid(alpha=0.3)


# 6. 第四个子图（第1行第1列）：损失对比
axes[1, 1].plot(epochs, train_loss, label='训练损失', color='blue')
axes[1, 1].plot(epochs, val_loss, label='验证损失', color='red', linestyle='--')
axes[1, 1].set_title('训练与验证损失对比')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('损失值')
axes[1, 1].legend()  # 显示图例
axes[1, 1].grid(alpha=0.3)


# 自动调整子图间距，避免标题/标签重叠
plt.tight_layout()

# 显示所有子图
plt.show()
