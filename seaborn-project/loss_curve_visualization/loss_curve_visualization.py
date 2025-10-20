# 导入必要的库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体，确保中文正常显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 设置随机种子，保证结果可复现
np.random.seed(42)

# 模拟训练记录
# 生成1到50的轮次数据（共50个轮次）
epochs = range(1, 51)

# 创建训练日志数据框
train_log = pd.DataFrame({
    # 为每个轮次重复2次（一次训练，一次验证），形成100条记录
    '轮次': np.repeat(epochs, 2),
    # 生成损失值：
    # 训练损失：随机正态分布值的累积和，初始值为10
    # 验证损失：随机正态分布值的累积和，初始值为12（比训练损失稍高，更符合实际情况）
    '损失': np.concatenate([
        np.random.randn(50).cumsum() + 10,  # 训练损失
        np.random.randn(50).cumsum() + 12  # 验证损失
    ]),
    # 标记每条记录是训练还是验证，前50条为训练，后50条为验证
    '类型': ['训练'] * 50 + ['验证'] * 50
})

# 查看训练日志的前几行和后几行，了解数据结构
print("训练日志数据示例：")
print(train_log.head())  # 前5行
print("\n")
print(train_log.tail())  # 后5行

# 用lineplot绘制分组曲线（自动处理图例）
# 创建图形，设置大小为10x6英寸
plt.figure(figsize=(10, 6))

# 使用seaborn的lineplot绘制折线图
# data=train_log：指定数据源
# x='轮次'：x轴为训练轮次
# y='损失'：y轴为损失值
# hue='类型'：根据"类型"列分组，不同组用不同颜色
# style='类型'：根据"类型"列分组，不同组用不同线条样式
# markers=True：显示数据点标记
# dashes=False：不使用虚线，都用实线（如果为True会自动使用不同线条样式）
sns.lineplot(data=train_log, x='轮次', y='损失', hue='类型', style='类型',
             markers=True, dashes=False)

# 设置图表标题
plt.title('模型训练与验证损失曲线')

# 添加网格线，alpha=0.3设置透明度为30%
plt.grid(alpha=0.3)

# 显示图表
plt.show()
