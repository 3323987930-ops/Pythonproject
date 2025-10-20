# 导入必要的库
import pandas as pd  # 用于数据处理和分析
import numpy as np  # 用于生成随机数据
import matplotlib.pyplot as plt  # 用于基本绘图
import seaborn as sns  # 用于更美观的统计可视化

# 设置中文字体，确保中文正常显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 设置随机种子，使每次运行生成相同的数据，保证结果可复现
np.random.seed(42)

# 生成模拟数据（如神经网络输入特征）
# 使用pandas的DataFrame创建一个包含两列的数据表
data = pd.DataFrame({
    # 生成1000个符合正态分布(均值为0，标准差为1)的随机数，作为特征1
    '特征1': np.random.normal(0, 1, 1000),
    # 生成1000个符合指数分布(尺度参数为2)的随机数，作为特征2
    '特征2': np.random.exponential(2, 1000)
})

# 打印数据的前5行，查看数据格式
print("数据前5行:")
print(data.head())

# 1. 单变量分布（直方图+核密度曲线）
# 创建一个图形对象，设置大小为10x5英寸
plt.figure(figsize=(10, 5))

# 使用seaborn的histplot函数绘制直方图
# data=data：指定要使用的数据
# x='特征1'：指定要绘制分布的变量
# kde=True：是否添加核密度曲线
# bins=30：直方图的分箱数量
# color='blue'：设置图形颜色为蓝色
sns.histplot(data=data, x='特征1', kde=True, bins=30, color='blue')

# 设置图表标题
plt.title('特征1的分布')

# 显示图形
plt.show()

# 为了更全面，我们也绘制特征2的单变量分布
plt.figure(figsize=(10, 5))
sns.histplot(data=data, x='特征2', kde=True, bins=30, color='green')
plt.title('特征2的分布')
plt.show()

# 2. 多变量分布（pairwise关系图）
# 使用seaborn的pairplot函数绘制变量间的关系图
# data：指定要使用的数据
# diag_kind='kde'：对角线使用核密度图
# corner=True：只显示左下角的图形，避免重复
sns.pairplot(data, diag_kind='kde', corner=True)

# 设置整个图表的标题，y=1.02是为了避免标题与图形重叠
plt.suptitle('特征间关系分布', y=1.02)

# 显示图形
plt.show()
