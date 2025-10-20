import pandas as pd
# 加载CSV文件（最常用）
df = pd.read_csv('dataset.csv')
# 查看数据基本信息
print(df.head())  # 查看前5行
print(df.shape)   # 数据集形状 (样本数, 特征数)
print(df.info())  # 各列数据类型和缺失值情况