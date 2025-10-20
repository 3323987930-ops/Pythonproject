import pandas as pd

# 加载数据
df = pd.read_csv('values.csv')
print("原始数据：")
print(df)

# 标准化（均值为0，标准差为1）
df['normalized'] = (df['value'] - df['value'].mean()) / df['value'].std()

# 归一化（缩放到[0,1]范围）
df['scaled'] = (df['value'] - df['value'].min()) / (df['value'].max() - df['value'].min())

print("\n处理后的数据：")
print(df)

# 查看处理后的统计量
print("\n标准化后的均值和标准差：")
print(f"均值：{df['normalized'].mean():.2f}，标准差：{df['normalized'].std():.2f}")
print("\n归一化后的最小值和最大值：")
print(f"最小值：{df['scaled'].min()}，最大值：{df['scaled'].max()}")
