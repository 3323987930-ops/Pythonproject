import pandas as pd

# 加载数据集
df = pd.read_csv('time_series_data.csv')
print("原始数据及数据类型：")
print(df)
print("\n原始timestamp列的数据类型：", df['timestamp'].dtype)

# 转换为时间格式
df['timestamp'] = pd.to_datetime(df['timestamp'])
print("\n转换后timestamp列的数据类型：", df['timestamp'].dtype)

# 设置时间索引
df = df.set_index('timestamp')
print("\n设置时间索引后的数据：")
print(df)

# 提取时间特征（用于时序模型）
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek  # 0=周一, 6=周日
print("\n提取时间特征后的数据：")
print(df)

# 滑动窗口（生成时序特征）
df['rolling_mean'] = df['value'].rolling(window=7).mean()  # 7个观测值的滑动平均
print("\n添加7个观测值滑动平均后的结果：")
print(df)
