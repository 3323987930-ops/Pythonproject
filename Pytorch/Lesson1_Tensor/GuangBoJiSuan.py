import numpy as np
import torch

# 广播
t1 = torch.arange(3)
t1+t1

# 标量与任意形状的张量
t1+1
t1+torch.tensor(1)
t2 = torch.zeros(3,4)
t2+1

# 相同维度，不同形状的张量之间的计算
t2 = torch.zeros(3,4)
t21 = torch.ones(1,4)
t2+t21 # t21与t2在第一个分量上取值不同，但在该分量上，t21的取值为1，因此可以广播
t22 = torch.ones(3,1)
t2+t22
# tensor([[1., 1., 1., 1.],
#         [1., 1., 1., 1.],
#         [1., 1., 1., 1.]])
t23 = torch.ones(2,4)
# t2+t23 # 分量上取值不同,但不为1，不能广播
t3 = torch.zeros(3,4,5)
t31 = torch.ones(3,4,1)
t3+t31
t32 = torch.ones(3,1,5)
t3+t32

# 不同维度的张量之间的计算
t2 = torch.arange(4).reshape(2,2)
t2.reshape(1,2,2)
t3 = torch.zeros(3,2,2)
t2+t3

# 逐点运算
t1 = torch.tensor([1,2])
t1 = torch.tensor([3,4])
torch.add(t1,t2) # +
torch.subtract(t1,t2) # -
torch.multiply(t1,t2) # *
torch.divide(t1,t2) # /

t = torch.randn(5) # 随机符合标准正态分布的数
# t本身没影响
torch.round(t) # 四舍五入
torch.abs(t) # 返回绝对值
torch.ceil(t) # 向上取整
torch.floor(t) # 向下取整
torch.neg(t) # 返回相反的数
# 若要对原对象进行修改，使用_()的表达形式
t.abs_()

torch.exp(t) # t作为指数的幂运算，要求t为float类型
torch.expm1(t) # exp(t)-1
torch.exp2(t) # 2的t次方
# torch.pow(t,n) t的n次幂
torch.sqrt(t) # t的平方根
torch.square(t) # 返回输入元素的平方
torch.log(t) # 返回以e为底的对数
torch.log1p(t) # 返回一个加自然对数的输入数组
torch.sin(t) # 三角运算
# tensor的大多数计算只能作用于tensor对象

# 排序运算
t =torch.tensor([1.0,6.0,1.2])
t1 = torch.sort(t)
# torch.return_types.sort(
# values=tensor([1.0000, 1.2000, 6.0000]),
# indices=tensor([0, 2, 1])) 原来元素的索引
torch.sort(t,descending=True) # 降序

# 规约运算

# dist计算距离
# p取1：街道距离
# p取2：欧拉距离

t2 = torch.arange(12).reshape(3,4)
torch.sum(t2,dim=0) # 按行求和
t3 = torch.arange(24).float().reshape(2,3,4)
t31=torch.sum(t3,dim=0)
t32=torch.sum(t3,dim=1)
t33=torch.sum(t3,dim=2)
# tensor([[12., 14., 16., 18.],
#         [20., 22., 24., 26.],
#         [28., 30., 32., 34.]])
# tensor([[12., 15., 18., 21.],
#         [48., 51., 54., 57.]])
# tensor([[ 6., 22., 38.],
#         [54., 70., 86.]])

t22 = torch.randn(3,4)
torch.sort(t22)
t221=torch.sort(t22,dim=1,descending=True) # 当 dim=0 时，排序会沿着行方向（纵向）对每一列进行独立排序








