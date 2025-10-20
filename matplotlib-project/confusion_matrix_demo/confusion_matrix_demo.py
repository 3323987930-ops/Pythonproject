import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 设置中文字体（确保中文正常显示）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 1. 模拟分类结果数据
# 生成100个真实标签（0、1、2三个类别随机分布）
y_true = np.random.randint(0, 3, 100)  # 真实标签
# 生成100个预测标签（模拟模型预测结果）
y_pred = np.random.randint(0, 3, 100)  # 预测标签


# 2. 计算混淆矩阵
# 混淆矩阵是一个方阵，行表示真实类别，列表示预测类别
cm = confusion_matrix(y_true, y_pred)
print("混淆矩阵数值：")
print(cm)


# 3. 可视化混淆矩阵（使用seaborn的热力图）
plt.figure(figsize=(8, 6))  # 画布大小8x6英寸

# 绘制热力图
sns.heatmap(
    cm,                  # 混淆矩阵数据
    annot=True,          # 在单元格中显示数值
    fmt='d',             # 数值格式为整数（d表示decimal）
    cmap='Blues',        # 颜色映射（蓝色系，数值越大颜色越深）
    xticklabels=['类别0', '类别1', '类别2'],  # x轴标签（预测类别）
    yticklabels=['类别0', '类别1', '类别2']   # y轴标签（真实类别）
)

# 添加标签和标题
plt.xlabel('预测标签')   # x轴：模型预测的类别
plt.ylabel('真实标签')   # y轴：实际的真实类别
plt.title('混淆矩阵')     # 图表标题

# 显示图形
plt.show()
