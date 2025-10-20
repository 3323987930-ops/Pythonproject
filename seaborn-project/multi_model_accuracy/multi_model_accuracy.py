# 导入必要的库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体，确保中文正常显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 设置随机种子，保证结果可复现
np.random.seed(42)

# 模拟多组实验数据（3个模型的训练准确率）
exp_data = pd.DataFrame({
    # 生成1-20的轮次数据，每个轮次重复3次（对应3个模型）
    'epoch': np.tile(range(1, 21), 3),
    # 生成准确率数据：随机数的累积和/10 + 0.5，确保准确率在0.5-1.0之间递增
    'accuracy': np.random.rand(60).cumsum() / 10 + 0.5,
    # 为每个模型标记名称，每个模型对应20个轮次数据
    'model': np.repeat(['模型A', '模型B', '模型C'], 20)
})

# 查看数据的前几行，了解数据结构
print("实验数据示例：")
print(exp_data.head())
print("\n各模型数据量：")
print(exp_data['model'].value_counts())

# 创建网格子图，按model分组展示
# FacetGrid用于创建条件网格图，按指定列分组展示多个子图
# col='model'：按model列的值分组，每个值对应一个子图
# col_wrap=3：每行最多显示3个子图（这里刚好3个模型，会显示为一行）
# height=4：每个子图的高度为4英寸
g = sns.FacetGrid(exp_data, col='model', col_wrap=3, height=4)

# 在每个子图上绘制折线图
# map()方法用于在每个子图上应用绘图函数
# sns.lineplot：使用折线图
# 'epoch'：x轴数据
# 'accuracy'：y轴数据
# marker='o'：在数据点上显示圆形标记
g.map(sns.lineplot, 'epoch', 'accuracy', marker='o', color='steelblue')

# 设置每个子图的标题
# {col_name}会自动替换为每个分组的名称（模型A、模型B、模型C）
g.set_titles('{col_name}准确率曲线')

# 设置坐标轴标签
# x轴标签为"轮次"，y轴标签为"准确率"
g.set_axis_labels('轮次', '准确率')

# 调整子图之间的间距，避免标题和标签重叠
plt.tight_layout()

# 显示图表
plt.show()
