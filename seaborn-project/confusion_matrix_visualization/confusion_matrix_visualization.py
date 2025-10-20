# 导入必要的库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 设置中文字体，确保中文正常显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 设置随机种子，保证结果可复现
np.random.seed(42)

# 模拟多分类结果
# 生成200个0-3之间的随机整数，代表真实类别（4个类别：0,1,2,3）
y_true = np.random.randint(0, 4, 200)
# 生成200个0-3之间的随机整数，代表预测类别
y_pred = np.random.randint(0, 4, 200)

# 计算混淆矩阵
# 混淆矩阵展示了真实类别与预测类别的对应关系
# 对角线元素表示预测正确的数量，非对角线表示预测错误的数量
cm = confusion_matrix(y_true, y_pred)

# 打印原始混淆矩阵数组
print("原始混淆矩阵:")
print(cm)

# 转换为DataFrame便于标注行列名称
# index设置行索引为真实类别："真实0"到"真实3"
# columns设置列索引为预测类别："预测0"到"预测3"
cm_df = pd.DataFrame(cm,
                     index=[f'真实{i}' for i in range(4)],
                     columns=[f'预测{i}' for i in range(4)])

# 打印转换后的DataFrame
print("\n带标签的混淆矩阵:")
print(cm_df)

# 创建图形，设置大小为8x6英寸
plt.figure(figsize=(8, 6))

# 使用热图展示混淆矩阵
# cm_df：要可视化的数据
# annot=True：在热图上显示数值
# fmt='d'：数值格式为整数（d表示decimal整数）
# cmap='Blues'：使用蓝色系的颜色映射，数值越大颜色越深
# cbar=False：不显示颜色条
# linewidths=0.5：每个单元格之间的间隔线宽度
sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=True,
            linewidths=0.5)

# 设置图表标题
plt.title('分类模型混淆矩阵')

# 显示图表
plt.show()
