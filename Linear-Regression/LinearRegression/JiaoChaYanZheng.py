# from sklearn.model_selection import KFold
# import numpy as np
#
# X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]])
# y = np.array([1, 2, 3, 4, 5, 6])
#
# kf = KFold(n_splits=3, shuffle=True, random_state=42)  # 3折，打乱数据
# for train_index, val_index in kf.split(X):
#     X_train, X_val = X[train_index], X[val_index]
#     y_train, y_val = y[train_index], y[val_index]
#     print(f"训练集索引: {train_index}, 验证集索引: {val_index}")

from sklearn.model_selection import StratifiedKFold
# import numpy as np
#
# X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]])
# y = np.array([0, 0, 0, 1, 1, 1])  # 平衡的二分类数据
#
# skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
# for train_index, val_index in skf.split(X, y):
#     print(f"训练集标签: {y[train_index]}, 验证集标签: {y[val_index]}")

# import numpy as np
# from sklearn.model_selection import LeaveOneOut
# X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]])
# loo = LeaveOneOut()
# for train_index, val_index in loo.split(X):  # X为n个样本
#     print(f"训练集大小: {len(train_index)}, 验证集大小: {len(val_index)}")  # 每次验证集1个样本


from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

data = load_iris()
X, y = data.data, data.target
model = LogisticRegression()

# 5折交叉验证，评估准确率
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"各折准确率: {scores}")
print(f"平均准确率: {scores.mean():.2f}")