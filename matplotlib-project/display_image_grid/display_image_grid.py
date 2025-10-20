import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体（确保标题中文正常显示）
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 模拟手写数字图像集：100张28x28的灰度图
# 形状为(样本数, 高度, 宽度)，值范围[0,1)（模拟灰度值）
images = np.random.rand(100, 28, 28)

# 创建4x4的子图网格，画布大小8x8英寸
# fig：画布对象，axes：4x4的子图数组
fig, axes = plt.subplots(4, 4, figsize=(8, 8))

# 遍历所有子图（使用axes.flat将2D数组转为1D迭代器）
for i, ax in enumerate(axes.flat):
    # 显示第i个图像，使用灰度颜色映射
    ax.imshow(images[i], cmap='gray')

    # 关闭坐标轴（图像展示中通常不需要坐标轴）
    ax.axis('off')

    # 为每个子图添加标题，显示样本编号
    ax.set_title(f'样本 {i + 1}')

# 自动调整子图间距，避免标题或图像重叠
plt.tight_layout()

# 显示整个画布
plt.show()
