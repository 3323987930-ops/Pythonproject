import pandas as pd

# 加载数据
df = pd.read_csv('people_data.csv')
print("原始数据：")
print(df, "\n")

# 1. 特征组合：生成新特征
df['ratio'] = df['weight'] / df['height']  # 体重/身高比率（可反映体型）
print("===== 特征组合后 =====")
print(df[['name', 'weight', 'height', 'ratio']])  # 只展示相关列


# 2. 特征离散化：将连续值分箱
df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 18, 30, 50, 100],  # 划分区间
    labels=['child', 'young', 'middle', 'old']  # 每个区间的标签
)
print("\n===== 特征离散化后 =====")
print(df[['name', 'age', 'age_group']])  # 只展示相关列

# 完整结果
print("\n===== 最终数据集 =====")
print(df)
