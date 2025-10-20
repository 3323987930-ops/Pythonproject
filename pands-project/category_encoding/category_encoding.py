import pandas as pd

# 加载数据集
df = pd.read_csv('products.csv')

# 查看原始数据
print("原始数据集：")
print(df)
print("\n数据集形状：", df.shape)

# 方式1：One-Hot编码（适用于无顺序的类别：category列）
one_hot = pd.get_dummies(df['category'], prefix='cat')
df_encoded = pd.concat([df, one_hot], axis=1).drop('category', axis=1)

print("\nOne-Hot编码后的数据集：")
print(df_encoded)

# 方式2：标签编码（适用于有顺序的类别：size列）
df_encoded['size_encoded'] = df_encoded['size'].map({'S': 0, 'M': 1, 'L': 2})

print("\n添加标签编码后的数据集：")
print(df_encoded)
