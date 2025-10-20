import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 设置中文字体支持（解决中文乱码问题）
sns.set(font='SimHei', font_scale=1.2)  # font_scale=1.2放大字体1.2倍

# 设置整体风格（深度学习中常用白色背景风格）
sns.set_style("whitegrid")  # 带网格的白色背景
# 可选风格：darkgrid(深色网格)、white(纯白)、dark(深色)、ticks(带刻度)


# 生成测试数据（演示配置效果）
np.random.seed(42)  # 设置随机种子，确保结果可复现
data = pd.DataFrame({
    '类别': ['A', 'B', 'C', 'A', 'B', 'C'] * 20,
    '数值': np.random.randn(120) * 10 + [10, 20, 30, 15, 25, 35] * 20
})

# 绘制箱线图演示配置效果
plt.figure(figsize=(10, 6))
sns.boxplot(x='类别', y='数值', data=data)
plt.title('不同类别的数值分布')  # 中文标题
plt.xlabel('类别名称')          # 中文x轴标签
plt.ylabel('数值大小')          # 中文y轴标签
plt.show()
