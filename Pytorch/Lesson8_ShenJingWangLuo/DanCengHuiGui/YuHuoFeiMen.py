import torch
from torch.nn import functional as F
# ----------------------------------------------------------------------------------------------------------------------
# torch.nn.functional实现单层二分类网络的正向传播
# X=torch.tensor([[0,0],[1,0],[0,1],[1,1]], dtype=torch.float32)
# torch.random.manual_seed(420)
# dense=torch.nn.Linear(2,1)
# zhat=dense(X)
# sigma=F.sigmoid(zhat)
# y=[int(x) for x in sigma>=0.5]
# print(y)
# torch.sign(zhat)#符号函数、阶跃函数sign
# print(torch.sign(zhat))
# F.relu(zhat)#relu
# print(F.relu(zhat))
# torch.tanh(zhat)#tanh
# print(torch.tanh(zhat))
# -----------------------------------------------------------------------------------------------------------------------
# #多分类神经网络中softmax的运用   sofemax函数表达：torch.exp(z)/torch.sum(torch.exp(z))
# X=torch.tensor([[[1,2,3,4],[2,3,4,5],[3,4,5,6]],[[2,3,4,5],[4,5,6,7],[3,4,5,6]]],dtype=torch.float32)
# y1=torch.softmax(X,dim=0)#第二个参数dim代表计算的维度
# print(y1)
# y2=torch.softmax(X,dim=1)
# print(y2)
# y3=torch.softmax(X,dim=2)
# print(y3)
# dim=0：跨样本比较（2个样本间的 softmax）
# dim=1：跨行比较（每个样本内3行间的 softmax）
# dim=2：跨列比较（每个样本内4列间的 softmax）
# X=torch.tensor([[1,0,0],
#                 [1,1,0],
#                 [1,0,1],
#                 [1,1,1]],dtype=torch.float32)#特征张量
# andgate=torch.tensor([[0],[0],[0],[1]],dtype=torch.float32)
# w=torch.tensor([-0.2,0.15,0.15],dtype=torch.float32)#权重向量
# def LogisticR(X,w):
#     zhat=torch.mv(X,w)#mv表示二阶张量与一阶张量相乘
#     sigma=1/(1+torch.exp(-zhat))
#     #sigma=torch.sigmoid(zhat)
#     andhat=torch.tensor([int(x) for x in sigma>=0.5],dtype=torch.float32)#将判断是否大于等于0.5得出的ture,false结果转换为1和0
#     return sigma,andhat
# # sigma,andhat=LogisticR(X,w)
# # print(sigma,andhat)
X=torch.tensor([[1,0,0],[1,1,0],[1,0,1],[1,1,1]], dtype=torch.float32)
andgate=torch.tensor([0,0,0,1], dtype=torch.float32)
def AND(X):
    w = torch.tensor([-0.2, 0.15, 0.15], dtype=torch.float32)
    zhat=torch.mv(X,w)
    andhat=torch.tensor([int(x) for x in zhat>=0],dtype=torch.float32)
    return andhat
andhat=AND(X)#使用直线来划分两个类别的点，也就是阶跃函数划分与门数据的函数
print(andhat)
#----------------------------------------------------------------------------------------------------
#或门
X=torch.tensor([[1,0,0],[1,1,0],[1,0,1],[1,1,1]], dtype=torch.float32)
andgate=torch.tensor([0,0,0,1], dtype=torch.float32)
def OR(X):
    w = torch.tensor([-0.08, 0.15, 0.15], dtype=torch.float32)
    zhat=torch.mv(X,w)
    yhat=torch.tensor([int(x) for x in zhat>=0],dtype=torch.float32)
    return yhat
yhat=OR(X)#使用直线来划分两个类别的点，也就是阶跃函数划分或											门数据的函数
print(yhat)
X=torch.tensor([[1,0,0],[1,1,0],[1,0,1],[1,1,1]], dtype=torch.float32)
andgate=torch.tensor([0,0,0,1], dtype=torch.float32)
def XOR(X):
    input_1=X#输入值
    sigma_nand=NAND(input_1)#与非门
    sigma_or=OR(input_1)#或门
    x0=torch.tensor([1,1,1,1],dtype=torch.float32)
    #输出层
    input_2=torch.cat((x0.view(4,1),sigma_nand.view(4,1),sigma_or.view(4,1)),dim=1)#默认横向拼接，利用view转换为四行一列
    y_and=AND(input_2)
    return y_and