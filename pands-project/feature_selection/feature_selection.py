import pandas as pd

# 加载数据集
df = pd.read_csv('ml_dataset.csv')

# 查看原始数据
print("原始数据集：")
print(df)
print("\n数据集形状：", df.shape)

# 选择特征列（排除标签列purchase）
features = df[['age', 'income', 'education', 'work_experience']]
print("\n特征列：")
print(features)

# 选择标签列（模型要预测的目标：是否购买）
labels = df['purchase']
print("\n标签列：")
print(labels)

# 按条件筛选样本（过滤age<100的样本，排除异常值）
filtered_df = df[df['age'] < 100]
print("\n筛选后的数据集（age<100）：")
print(filtered_df)
print("\n筛选后的数据集形状：", filtered_df.shape)
