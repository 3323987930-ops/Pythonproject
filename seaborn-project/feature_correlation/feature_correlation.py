# 导入必要的库
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体，确保中文正常显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 生成带相关性的特征数据
np.random.seed(42)  # 设置随机种子，保证结果可复现

# 生成10个样本，每个样本有5个特征的随机数据
# np.random.randn生成符合标准正态分布（均值0，标准差1）的随机数
features = np.random.randn(10, 5)

# 计算特征之间的相关系数矩阵
# 相关系数矩阵是一个5×5的矩阵，其中每个元素(i,j)表示特征i和特征j之间的相关系数
# 相关系数范围在[-1,1]之间，1表示完全正相关，-1表示完全负相关，0表示无相关
features_corr = np.corrcoef(features)

# 打印相关系数矩阵
print("特征相关系数矩阵:")
print(features_corr)

# 相关性热图（深度学习中用于分析特征冗余）
plt.figure(figsize=(8, 6))  # 创建图形，设置大小为8x6英寸

# 使用seaborn的heatmap绘制相关性热图
# features_corr：要可视化的相关系数矩阵
# annot=True：在热图上显示具体的相关系数值
# cmap='coolwarm'：使用冷暖色调映射，红色表示正相关，蓝色表示负相关
# vmin=-1, vmax=1：设置颜色映射的范围为[-1,1]，与相关系数范围一致
# xticklabels和yticklabels：设置x轴和y轴的标签为特征名称
sns.heatmap(features_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1,
            xticklabels=[f'特征{i}' for i in range(5)],
            yticklabels=[f'特征{i}' for i in range(5)])

# 设置图表标题
plt.title('特征相关性矩阵')

# 显示图表
plt.tight_layout()  # 调整布局，避免标签被截断
plt.show()
