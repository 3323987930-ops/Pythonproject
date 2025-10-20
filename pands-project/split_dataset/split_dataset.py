import pandas as pd

# 加载数据
df = pd.read_csv('dataset.csv')
# 转换时间列格式（为时间拆分做准备）
df['timestamp'] = pd.to_datetime(df['timestamp'])
print("原始数据集：")
print(df, "\n")


# 方法1：随机拆分（适用于非时序数据）
print("===== 随机拆分 =====")
# 70%数据作为训练集（random_state确保结果可复现）
train_df = df.sample(frac=0.7, random_state=42)
# 剩余30%作为测试集（通过索引删除训练集数据）
test_df = df.drop(train_df.index)

print("训练集（70%）：")
print(train_df)
print("\n测试集（30%）：")
print(test_df)
print(f"\n训练集大小：{len(train_df)}，测试集大小：{len(test_df)}")


# 方法2：按时间拆分（适用于时序数据）
print("\n===== 按时间拆分 =====")
# 先按时间排序（关键步骤，确保时间顺序）
df_time = df.sort_index(ascending=True)  # 按时间升序排列
# 计算拆分点（80%训练，20%测试）
split_idx = int(len(df_time) * 0.8)
# 取前80%作为训练集，后20%作为测试集
train_time = df_time.iloc[:split_idx]
test_time = df_time.iloc[split_idx:]

print("按时间排序后的完整数据：")
print(df_time[['id', 'timestamp']])  # 只展示id和时间便于观察
print("\n时间拆分训练集（前80%）：")
print(train_time[['id', 'timestamp']])
print("\n时间拆分测试集（后20%）：")
print(test_time[['id', 'timestamp']])
print(f"\n时间拆分训练集大小：{len(train_time)}，测试集大小：{len(test_time)}")
