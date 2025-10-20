import numpy as np
import os
import matplotlib
import matplotlib.pyplot as plt
from plotly.express import imshow
from sympy.core.random import sample

#from holoviews.examples.gallery.demos.bokeh.lesmis_example import alpha
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

from sklearn.model_selection import train_test_split
from sklearn.datasets import make_moons
X,y = make_moons(n_samples=500, noise=0.30, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
plt.plot(X[:,0][y==0],X[:,1][y==0],'yo',alpha=0.6)
plt.plot(X[:,0][y==1],X[:,1][y==1],'bs',alpha=0.6)
#plt.show()

# 投票策略：软投票与硬投票
from sklearn.ensemble import RandomForestClassifier,VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
# - 硬投票：直接用类别值，少数服从多数
log_cif=LogisticRegression(random_state=42)
rnd_clf=RandomForestClassifier(random_state=42)
svm_clf=SVC(random_state=42)
voting_clf=VotingClassifier(estimators=[('lr',log_cif),('rf',rnd_clf),('svc',svm_clf)],voting='hard')
voting_clf.fit(X_train,y_train)
for clf in (log_cif,rnd_clf,svm_clf,voting_clf):
    clf.fit(X_train,y_train)
    y_pred=clf.predict(X_test)
    print(clf.__class__.__name__,accuracy_score(y_test,y_pred))
# LogisticRegression 0.864
# RandomForestClassifier 0.896
# SVC 0.896
# VotingClassifier 0.904

# - 软投票：各自分类器的概率值进行加权平均
log_cif=LogisticRegression(random_state=42)
rnd_clf=RandomForestClassifier(random_state=42)
svm_clf=SVC(probability=True,random_state=42)
voting_clf=VotingClassifier(estimators=[('lr',log_cif),('rf',rnd_clf),('svc',svm_clf)],voting='soft')
voting_clf.fit(X_train,y_train)
for clf in (log_cif,rnd_clf,svm_clf,voting_clf):
    clf.fit(X_train,y_train)
    y_pred=clf.predict(X_test)
    # print(clf.__class__.__name__,accuracy_score(y_test,y_pred))
# LogisticRegression 0.864
# RandomForestClassifier 0.896
# SVC 0.896
# VotingClassifier 0.92

# Bagging策略
# - 首先对训练数据集进行多次采样，保证每次得到的采样数据都是不同的
# - 分别训练多个模型，例如树模型
# - 预测时需得到所有模型结果再进行集成
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

bag_clf=BaggingClassifier(DecisionTreeClassifier(),
                  n_estimators=500,
                  max_samples=100,
                  bootstrap=True,
                  n_jobs=-1,
                  random_state=42)
bag_clf.fit(X_train,y_train)
y_pred=bag_clf.predict(X_test)
print(accuracy_score(y_test,y_pred))# 0.904
tree_clf=DecisionTreeClassifier(random_state=42)
tree_clf.fit(X_train,y_train)
y_pred_tree=tree_clf.predict(X_test)
print(accuracy_score(y_test,y_pred_tree))# 0.856

# 决策边界 ，With Bagging对比试验
from matplotlib.colors import ListedColormap
def plot_decision_boundaries(clf, X, y,axes=[-1.5,2.5,-1,1.5],alpha=0.5,contour=True):
    x1s = np.linspace(axes[0],axes[1], 100)
    x2s = np.linspace(axes[2],axes[3], 100)
    x1,x2=np.meshgrid(x1s,x2s)
    X_new =np.c_[x1.ravel(),x2.ravel()]
    y_pred=clf.predict(X_new).reshape(x1.shape)
    custom_cmap = ListedColormap(['#fafab0', '#9898ff', '#a0faa0'])
    plt.contourf(x1, x2, y_pred, cmap=custom_cmap, alpha=0.3)
    if contour:
        custom_cmap2 = ListedColormap(['#7d7d58', '#4c4c7f', '#507d50'])
        plt.contour(x1, x2, y_pred, cmap=custom_cmap2, alpha=0.8)
    plt.plot(X[:, 0][y == 0], X[:, 1][y == 0], 'yo', alpha=0.6)
    plt.plot(X[:, 0][y == 0], X[:, 1][y == 1], 'bs', alpha=0.6)
    plt.axis(axes)
    plt.xlabel('x1')
    plt.xlabel('x2')

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plot_decision_boundaries(tree_clf, X, y)
plt.title('Decision Tree')
plt.subplot(1,2,2)
plot_decision_boundaries(bag_clf, X, y)
plt.title('Decision Tree With Bagging')
plt.show()

# OOB策略 ,利用剩下的数据做验证集
bag_clf=BaggingClassifier(DecisionTreeClassifier(),
                  n_estimators=500,
                  max_samples=100,
                  bootstrap=True,
                  n_jobs=-1,
                  random_state=42,
                  oob_score=True)
bag_clf.fit(X_train,y_train)
print(bag_clf.oob_score_)# 0.9253333333333333
y_pred=bag_clf.predict(X_test)
print(accuracy_score(y_test,y_pred))# 0.904
print(bag_clf.oob_decision_function_) # 每个样本属于这个类别和不属于这个类别的概率值


#随机森林
from sklearn.ensemble import RandomForestClassifier
rf_clf=RandomForestClassifier()
rf_clf.fit(X_train,y_train)

# 特征重要性：
# sklearn中是看每个特征的平均深度
from sklearn.datasets import load_iris
iris = load_iris()
rf_clf = RandomForestClassifier(n_estimators=500,n_jobs=-1)
rf_clf.fit(iris['data'],iris['target'])
for name,score in zip(iris['feature_names'],rf_clf.feature_importances_):
    print (name,score)

# Mnist中哪些特征比较重要呢？
from sklearn.datasets import fetch_openml

# 使用 fetch_openml 下载 MNIST 数据集
# 注意：'mnist_784' 是这个数据集在 OpenML 上的 ID
mnist = fetch_openml('mnist_784', version=1, as_frame=False)

rf_clf = RandomForestClassifier(n_estimators=500,n_jobs=-1)
rf_clf.fit(mnist['data'],mnist['target'])
print(rf_clf.feature_importances_)
def plot_digits(data):
    image=data.reshape(28,28)
    plt,imshow(image,cmap=matplotlib.cm.hot)
    plt.axis('off')
    plt.show()
plot_digits(rf_clf.feature_importances_)
char=plt.colorbar(ticks=[rf_clf.feature_importances_.min(),rf_clf.feature_importances_.max()])
char.ax.set_yticklabels(['Not important','Very important'])

#Boosting-提升策略

# 以SVM分类器为例来演示AdaBoost的基本策略
from sklearn.svm import SVC
m=len(X_train)
plt.figure(figsize=(14,5))
for subplot,learning_rate in ((121,1),(122,0.5)):
    sample_weight=np.ones(m)
    plt.subplot(subplot)
    for i in range(5):
        svm_clf=SVC(kernel='rbf',C=0.05,random_state=42).fit(X_train,y_train,sample_weight=sample_weight)
        y_pred = svm_clf.predict(X_train)
        sample_weight[y_pred!=y_train]*=(1+learning_rate)
        plot_decision_boundaries(svm_clf,X,y,alpha=0.2)
        plt.title('learning rate = '+str(learning_rate))
    if subplot == 121:
        plt.text(-0.7, -0.65, "1", fontsize=14)
        plt.text(-0.6, -0.10, "2", fontsize=14)
        plt.text(-0.5, 0.10, "3", fontsize=14)
        plt.text(-0.4, 0.55, "4", fontsize=14)
        plt.text(-0.3, 0.90, "5", fontsize=14)
# plt.show()

#AdaBoost
from sklearn.ensemble import AdaBoostClassifier
ada_clf = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),
                   n_estimators = 200,
                   learning_rate = 0.5,
                   random_state = 42
)
ada_clf.fit(X_train,y_train)
plot_decision_boundaries(ada_clf,X,y)

# Gradient Boosting





















