import matplotlib.pyplot as plt
import numpy as np

# 1. 设置中文字体（避免中文乱码）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
# 可选：设置字体大小
plt.rcParams["font.size"] = 12

# 2. 创建画布和子图
# fig：画布对象（整个绘图区域）
# ax：子图对象（实际绘图的区域）
fig, ax = plt.subplots(figsize=(10, 6))  # 10x6英寸的画布

# 3. 准备并绘制数据（以柱状图为例）
scores = [65, 78, 90, 85, 72, 68, 95, 88, 76, 82]
students = ['张三', '李四', '王五', '赵六', '钱七', '孙八', '周九', '吴十', '郑一', '王二']

# 绘制柱状图
ax.bar(students, scores, color='skyblue')

# 添加标题和标签
ax.set_title('学生成绩分布')  # 标题
ax.set_xlabel('学生姓名')      # x轴标签
ax.set_ylabel('成绩')          # y轴标签

# 调整x轴标签角度（避免重叠）
plt.xticks(rotation=45)

# 调整布局（避免标签被截断）
plt.tight_layout()

# 显示图形
plt.show()