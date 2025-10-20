import numpy as np
import os
# %matplotlib inline
import matplotlib
import matplotlib.pyplot as plt
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
import warnings
from sklearn.linear_model import LinearRegression
warnings.filterwarnings('ignore')
np.random.seed(42)

# 回归方程 ：当作一个巧合就可以了，机器学习中核心思想是迭代更新
X=2*np.random.rand(100,1)
y=4+3*X+np.random.randn(100,1)
plt.plot(X,y,'b.')
plt.xlabel('X_1')
plt.ylabel('y')
plt.axis([0,2,0,15]) # x轴（0：2），y轴（0：15）
plt.show()

# 正则化模型的学习曲线对比
models_for_lc = [
    ("Ridge(α=1.0)", Ridge(alpha=1.0, random_state=42)),
    ("Lasso(α=0.01)", Lasso(alpha=0.01, random_state=42, max_iter=10000)),
    ("ElasticNet(α=0.01,l1_ratio=0.5)", ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=42, max_iter=10000)),
]

plt.figure(figsize=(14,4))
for idx, (label, model) in enumerate(models_for_lc, start=1):
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=poly_degree, include_bias=False)),
        ('scaler', StandardScaler()),
        ('model', model)
    ])
    plt.subplot(1, 3, idx)
    plot_learning_curves(pipeline, X_plot, y_plot)
    plt.title(label)
    if idx == 1:
        plt.axis([0,80,0,10])
    else:
        plt.axis([0,80,0,10])
plt.tight_layout()
plt.show()
X_b=np.c_[np.ones((100,1)),X] # c_拼接，左侧拼接全列一
theta_best=np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y) #np.linalg.inv求逆
# [[4.21509616]:偏置项
#  [2.77011339]]:权重项

# # 用两个点进行测试
X_new=np.array([[0],[2]])
X_new_b=np.c_[np.ones((2,1)),X_new]
y_predict=X_new_b.dot(theta_best)
# [[4.21509616]
#  [9.75532293]]
plt.plot(X_new,y_predict,'r--')
plt.plot(X,y,'b.')
plt.axis([0,2,0,15])
plt.show()

# 训练模型
lin_reg=LinearRegression()
lin_reg.fit(X,y)
lin_reg.intercept_ # 偏执参数 [4.21509616]
lin_reg.coef_ # 权重参数[[2.77011339]]

# 数据预处理：标准化：(X-mean)/std，归一化

# 批量梯度下降，核心解决方案，不光在线性回归中能用上，还在其他算法中能用上，比如神经网络
eta=0.1 # 学习率
n_iterations=1000 # 迭代次数
m=100 # 样本数
theta = np.random.randn(2,1)
for iterations in range(n_iterations):
    gradients=2/m*X_b.T.dot(X_b.dot(theta)-y) # gradients梯度
    theta=theta-eta*gradients #  更新theta
    # [[4.21509616]:偏置项
    #  [2.77011339]]:权重项
print(X_new_b.dot(theta))
# [[4.21509616]
#  [9.75532293]]
#
# # 不同的学习率
theta_path_bgd =[]
def plot_gradient_descent(theta,eta,theta_path=None):
    m=len(X_b)
    plt.plot(X,y,'b.')
    n_iterations =1000
    for iterations in range(n_iterations):
        y_predict = X_new_b.dot(theta)
        plt.plot(X_new,y_predict,'b-')
        gradients = 2 / m * X_b.T.dot(X_b.dot(theta) - y)  # gradients梯度
        theta = theta - eta * gradients
        if theta_path is not None:
            theta_path.append(theta)
    plt.xlabel('X_1')
    plt.axis([0, 2, 0, 15])
    plt.title('eta = {}'.format(eta))

theta =np.random.randn(2,1)

plt.figure(figsize=(10,4))
plt.subplot(131) # 一列，画三个，先画第一个
plot_gradient_descent(theta,eta=0.02)
plt.subplot(132) # 一列，画三个
plot_gradient_descent(theta,eta=0.1)
plt.subplot(133) # 一列，画三个
plot_gradient_descent(theta,eta=0.5)
plt.show()
#
# # 随机梯度下降
theta_path_sgd =[]
m=len(X_b)
n_epochs = 50
t0=5
t1=50 # 衰减的策略
def lenarning_schedule(t):
    return t0/(t1+t)
theta = np.random.randn(2,1)
for epoch in range(n_epochs): # 一次epoch相当于遍历一遍样本
    for i in range(m):
        if epoch < 10 and i < 10:
            y_predict = X_new_b.dot(theta)
            plt.plot(X_new, y_predict, 'r-')
        random_index = np.random.randint(m)
        xi = X_b[random_index:random_index+1]
        yi = y[random_index:random_index + 1]
        gradients = 2 * xi.T.dot(xi.dot(theta) - yi)
        eta = lenarning_schedule(n_epochs*m+i)
        theta=theta-eta*gradients
        theta_path_sgd.append(theta)
plt.plot(X, y, 'b.')
plt.axis([0, 2, 0, 15])
plt.show()

# MiniBatch方法
theta_path_mgd =[]
n_epochs = 50
minibatch = 16
theta = np.random.randn(2,1)
np.random.seed(42)
t=0
for epoch in range(n_epochs):
    shuffled_indices = np.random.permutation(m) # 对数据进行洗牌,打乱训练数据的索引
    X_b_shuffled = X_b[shuffled_indices]
    y_shuffled = y[shuffled_indices]
    for i in range(0,m,minibatch):
        t+=1
        xi=X_b_shuffled[i:i+minibatch]
        yi = y_shuffled[i:i + minibatch]
        gradients = 2/minibatch * xi.T.dot(xi.dot(theta) - yi)
        eta = lenarning_schedule(t)
        theta = theta - eta * gradients
        theta_path_mgd.append(theta)

# 生成BGD参数轨迹（用于路径对比）
theta_path_bgd = []
theta = np.random.randn(2,1)
eta_bgd = 0.1
for iteration in range(1000):
    gradients = 2/m * X_b.T.dot(X_b.dot(theta) - y)
    theta = theta - eta_bgd * gradients
    theta_path_bgd.append(theta.copy())

# # 3种策略的对比试验
theta_path_bgd = np.array(theta_path_bgd).reshape(-1,2)
theta_path_sgd = np.array(theta_path_sgd).reshape(-1,2)
theta_path_mgd = np.array(theta_path_mgd).reshape(-1,2)
plt.figure(figsize=(8,4))
plt.plot(theta_path_sgd[:,0],theta_path_sgd[:,1],'r-s',linewidth=1,label='SGD')
plt.plot(theta_path_mgd[:,0],theta_path_mgd[:,1],'g-+',linewidth=2,label='Mini-batch')
plt.plot(theta_path_bgd[:,0],theta_path_bgd[:,1],'b-o',linewidth=3,label='BGD')
plt.legend(loc='upper left')
plt.axis([3.5,4.5,2.0,4.0])
plt.show()
#
# 多项式回归
from sklearn.preprocessing import PolynomialFeatures
m=100
X=6*np.random.rand(m,1)-3
y=0.5*X**2+X+np.random.randn(m,1) # 高斯抖动
plt.plot(X,y,'b.')
plt.xlabel('X')
plt.ylabel('y')
plt.axis([-3,3,-5,10])
plt.show()
poly_features=PolynomialFeatures(degree=2,include_bias=False) # 生成多项式特征，include_bias=False:要不要加偏置项
X_poly=poly_features.fit_transform(X) # fit(X): 分析输入数据 X 的结构，比如特征的数量。transform(X): 根据 fit 阶段分析的结果，将原始数据 X 转换为新的多项式特征矩阵。
print(X[0]) # [-0.75275929]
print(X_poly[0]) # [-0.75275929  0.56664654] X,X**2
lin_reg=LinearRegression()
lin_reg.fit(X_poly,y)
print(lin_reg.intercept_) # 偏执参数 [-0.21865419]
print(lin_reg.coef_) # 权重参数 [[0.93366893 0.56456263]],y=0.93366893 x + 0.56456263 x**2 - 0.21865419

X_new=np.linspace(-3,3,100).reshape(100,1)
X_new_poly=poly_features.transform(X_new)
y_new=lin_reg.predict(X_new_poly)
plt.plot(X,y,'b.')
plt.plot(X_new,y_new,'r--',label='prediction')
plt.axis([-3,3,-5,10])
plt.legend()
plt.show()

# 流水线车间
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

plt.figure(figsize=(12,6))
for style,width,degree in (('g-',1,100),('b--',1,2),('r-+',1,1)):
    poly_features = PolynomialFeatures(degree=degree, include_bias=False)
    std=StandardScaler()
    lin_reg=LinearRegression()
    polynomial_reg=Pipeline([('poly_features',poly_features),
              ('StandardScaler',std),
              ('lin_reg',lin_reg)])
    polynomial_reg.fit(X,y)
    y_new_2=polynomial_reg.predict(X_new)
    plt.plot(X_new,y_new_2,style,label='degree '+str(degree),linewidth=width)
plt.plot(X,y,'b.')
plt.axis([-3,3,-5,10])
plt.legend()
plt.show()

# 数据样本数量对结果的影响
from sklearn.metrics import mean_squared_error # 均方误差
from sklearn.model_selection import train_test_split

def plot_learning_curves(model,X,y):
    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=0)
    train_errors=[]
    val_errors=[]
    for m in range(1,len(X_train)):
        model.fit(X_train[:m],y_train[:m])
        y_train_predict = model.predict(X_train[:m])
        y_val_predict = model.predict(X_val)
        train_errors.append(mean_squared_error(y_train[:m],y_train_predict[:m]))
        val_errors.append(mean_squared_error(y_val, y_val_predict))
    plt.plot(np.sqrt(train_errors),'r-+',linewidth=2,label='train_errors')
    plt.plot(np.sqrt(val_errors), 'b-', linewidth=3, label='val_errors')
    plt.xlabel('Trainsing set size')
    plt.ylabel('RMSE')
    plt.legend()
lin_reg=LinearRegression()
plot_learning_curves(lin_reg,X,y)
plt.axis([0,80,0,3])
plt.show()

# 多项式回归的过拟合风险
polynomial_reg=Pipeline([('poly_features',PolynomialFeatures(degree=25,include_bias=False)),
              ('lin_reg',LinearRegression())])
plot_learning_curves(polynomial_reg,X,y)
plt.axis([0,80,0,10])
plt.show()

# 正则化

from sklearn.linear_model import Ridge, Lasso, ElasticNet

# 为了展示正则化效果，使用较高阶多项式并标准化
poly_degree = 20
X_plot = X  # 复用前面生成的非线性数据 X, y
y_plot = y

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

models = [
    ("Ridge(α=1.0)", Ridge(alpha=1.0, random_state=42)),
    ("Lasso(α=0.01)", Lasso(alpha=0.01, random_state=42, max_iter=10000)),
    ("ElasticNet(α=0.01, l1_ratio=0.5)", ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=42, max_iter=10000)),
]

plt.figure(figsize=(12,6))
for label, model in models:
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=poly_degree, include_bias=False)),
        ('scaler', StandardScaler()),
        ('model', model)
    ])
    pipeline.fit(X_plot, y_plot)
    y_pred = pipeline.predict(X_new)
    plt.plot(X_new, y_pred, label=label)

plt.scatter(X_plot, y_plot, c='b', s=15, alpha=0.6, label='data')
plt.xlabel('X')
plt.ylabel('y')
plt.title('正则化对高阶多项式回归的影响 (degree={})'.format(poly_degree))
plt.legend()
plt.axis([-3,3,-5,10])
plt.show()
