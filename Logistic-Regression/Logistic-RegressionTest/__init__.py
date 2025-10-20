import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)
from sklearn import datasets

# 对于传统逻辑回归，要对标签做变换，也就是属于当前类别为1，其他类别为0

iris=datasets.load_iris()
# iris.keys()
# dict_keys(['data', 'target', 'frame', 'target_names', 'DESCR', 'feature_names', 'filename', 'data_module'])
X=iris['data'][:,3:] # 只提取了  花瓣宽度（petal width） 这一个特征。
y=(iris['target']==2).astype(np.int) # (iris['target'] == 2): 这是一个布尔（Boolean）运算。它会逐元素地检查 iris['target'] 数组中的每个值是否等于 2。如果等于 2，结果为 True。如果不等于 2，结果为 False。.astype(np.int): 这一步将布尔数组转换为整数数组。

# 逻辑回归
from sklearn.linear_model import LogisticRegression
log_res=LogisticRegression()
log_res.fit(X,y)

# 随着输入特征数值的变化，结果概率值也会随之变化
X_new=np.linspace(0,3,1000).reshape(-1,1) # 测试数据
# log_res.predict(X_new)
y_proba=log_res.predict_proba(X_new) # 预测概率值
# [[0.99925,0.00074][0.99924,0.00075]...]
plt.figure(figsize=(12,5))
decision_boundary=X_new[y_proba[:,1]>=0.5][0]
plt.plot([decision_boundary,decision_boundary],[-1,2],'k:',linewidth=2) # 中间线
plt.plot(X_new,y_proba[:,1],'g-',label='Iris-Virginica')
plt.plot(X_new,y_proba[:,0],'b--',label='Not Iris-Virginica')
plt.arrow(decision_boundary,0.08,-0.3,0,head_width=0.05,head_length=0.1,fc='b',ec='b') # 箭头
plt.arrow(decision_boundary,0.92,0.3,0,head_width=0.05,head_length=0.1,fc='g',ec='g')
plt.text(decision_boundary+0.02,0.15,'Decision Boundary',fontsize=16,color='k',ha='center')
plt.xlabel('Peta width(cm)',fontsize=16)
plt.ylabel('y_proba',fontsize=16)
plt.axis([0,3,-0.02,1.02])
plt.legend(loc='center left',fontsize=16)
plt.show()

# 绘制决策边界
# 1.构建坐标数据，合理范围当中，根据实际训练时输入数据来决定
# 2.整合坐标点，得到所有测试输入数据坐标点
# 3.预测，得到所有点的概率值
# 4.绘制等高线，完成决策边界
X=iris['data'][:,(2,3)] # (2,3):第二维第三维
y=(iris['target']==2).astype(np.int)
from sklearn.linear_model import LogisticRegression
log_res=LogisticRegression(C=10000) # C:正则化力度，越大，正则化越小
log_res.fit(X,y)
# 构建坐标数据
# print(X[:,0].min(),X[:,0].max()) # 1.0 6.9
# print(X[:,1].min(),X[:,1].max()) # 0.1 2.5
x0,x1=np.meshgrid(np.linspace(2.9,7,500).reshape(-1,1),np.linspace(0.8,2.7,200).reshape(-1,1))
X_new=np.c_[x0.ravel(),x1.ravel()]
y_proba=log_res.predict_proba(X_new)
plt.figure(figsize=(10,4))
plt.plot(X[y==0,0],X[y==0,1],'bs') # X[y==0, 0]: 选取 X 中所有 y 标签为 0 的样本,从这些被选中的样本中，再提取出它们的第一个特征（索引为 0 的列）。这些值将作为绘图的X 轴坐标
plt.plot(X[y==1,0],X[y==1,1],'g^')
# zz=y_proba[:,0].reshape(x0.shape)
zz=y_proba[:,1].reshape(x0.shape) # X[y==1,0]，与当前类别为1相似的概率
contour=plt.contour(x0,x1,zz,cmap=plt.cm.brg) # 绘制等高线
plt.clabel(contour)
plt.axis([2.9,7,0.8,2.7])
plt.text(3.5,1.5,'Not Vir',fontsize=16,color='b')
plt.text(6.5,2.3,'Vir',fontsize=16,color='g')
plt.show()

# 多分类问题：softmax
X=iris['data'][:,(2,3)] # (2,3):第二维第三维
y=(iris['target'])
softmax_reg=LogisticRegression(multi_class='multinomial',solver='lbfgs')
softmax_reg.fit(X,y)
x0,x1=np.meshgrid(np.linspace(0,8,500).reshape(-1,1),np.linspace(0,3.5,200).reshape(-1,1))
X_new=np.c_[x0.ravel(),x1.ravel()]
y_proba=softmax_reg.predict_proba(X_new)
y_predict=softmax_reg.predict(X_new)
zzl=y_proba[:,1].reshape(x0.shape)
zz=y_predict.reshape(x0.shape)
plt.figure(figsize=(10,4))
plt.plot(X[y==2,0],X[y==2,1],'g^',label='Iris-Virginica') # X[y==0, 0]: 选取 X 中所有 y 标签为 0 的样本,从这些被选中的样本中，再提取出它们的第一个特征（索引为 0 的列）。这些值将作为绘图的X 轴坐标
plt.plot(X[y==1,0],X[y==1,1],'bs',label='Iris-Versicolor')
plt.plot(X[y==0,0],X[y==0,1],'yo',label='Iris-Setosa')
from matplotlib.colors import ListedColormap
custom_cmap=ListedColormap(['#fafab0','#9898ff','#a0faa0'])
plt.contourf(x0,x1,zz,cmap=custom_cmap)
contour=plt.contour(x0,x1,zzl,cmap=plt.cm.brg) # 绘制等高线
plt.clabel(contour,inline=1,fontsize=12)
plt.xlabel("Petal length",fontsize=14)
plt.ylabel("Petal width",fontsize=14)
plt.legend(loc='center left',fontsize=14)
plt.axis([0,7,0,3.5])
plt.show()






