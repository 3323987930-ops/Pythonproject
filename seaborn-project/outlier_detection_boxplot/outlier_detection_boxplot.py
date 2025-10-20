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

# 模拟含异常值的特征数据
# 生成100个符合标准正态分布(均值0，标准差1)的正常数据
normal_data = np.random.normal(0, 1, 100)
# 添加3个明显偏离正常范围的异常值：5, -6, 7
outliers = [5, -6, 7]
# 合并正常数据和异常值，创建DataFrame
data = pd.DataFrame({
    '特征': np.concatenate([normal_data, outliers])
})

# 查看数据基本统计信息，包括异常值的影响
print("数据统计描述（包含异常值）：")
print(data.describe())

# 创建图形，设置大小为8x5英寸
plt.figure(figsize=(8, 5))

# 使用seaborn的boxplot绘制箱线图
# data=data：指定数据源
# x='特征'：要绘制箱线图的特征列
# color='lightblue'：设置箱体颜色为浅蓝色
sns.boxplot(data=data, x='特征', color='lightblue')

# 设置图表标题，明确指出包含异常值
plt.title('特征分布箱线图（含异常值）')

# 显示图表
plt.show()

# 额外：计算并打印异常值的具体位置
# 计算四分位数
q1 = data['特征'].quantile(0.25)
q3 = data['特征'].quantile(0.75)
iqr = q3 - q1  # 四分位距

# 定义异常值的阈值
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

# 找出异常值
outlier_data = data[(data['特征'] < lower_bound) | (data['特征'] > upper_bound)]
print("\n检测到的异常值：")
print(outlier_data)
