import pandas as pd

# 加载包含缺失值的CSV文件
df = pd.read_csv('dataset_with_missing.csv')

# 查看原始数据
print("原始数据：")
print(df.head())
print("\n数据集形状：", df.shape)

# 检查缺失值
print("\n每列缺失值数量：")
print(df.isnull().sum())

# 处理方式1：删除含缺失值的行
df_clean = df.dropna(axis=0)
print("\n删除缺失值后的数据集形状：", df_clean.shape)
print(df_clean)

# 处理方式2：填充缺失值
df_filled = df.fillna({
    'age': df['age'].mean(),        # 用均值填充年龄
    'gender': df['gender'].mode()[0],  # 用众数填充性别
    'score': df['score'].mean(),    # 用均值填充分数
    'passed': df['passed'].mode()[0]   # 用众数填充是否通过
})

print("\n填充缺失值后的前5行数据：")
print(df_filled.head())

# 确认填充后是否还有缺失值
print("\n填充后每列缺失值数量：")
print(df_filled.isnull().sum())
