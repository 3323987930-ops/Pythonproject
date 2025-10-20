import torch
import torch.nn as nn
from torch.nn import functional as F

# 假设我们有500条数据，20个特征，标签为3分类，我们现在要实现一个三层神经网络，这个神经网络的架构如下：
# 第一层有13个神经元，第二层有8个神经元，第三层事输出层，其中，第一层的激活函数事relu，第二层事sigmoid
# 确定数据
torch.random.manual_seed(420)
X = torch.randn((500, 20), dtype=torch.float32)  # 500个样本，20个特征
y = torch.randint(low=0, high=3, size=(500, 1), dtype=torch.float32)  # 3分类标签

class Model(nn.Module):
    def __init__(self, in_features=20, out_features=3):
        """
        in_features: 输入特征数 (输入层神经元数)
        out_features: 输出类别数 (输出层神经元数)
        """
        super(Model, self).__init__()
        # 定义网络层
        self.linear1 = nn.Linear(in_features, 13)  # 第一层 20→13
        self.linear2 = nn.Linear(13, 8)            # 第二层 13→8
        self.output = nn.Linear(8, out_features)  # 输出层 8→3
        # 定义激活函数
        self.relu = nn.ReLU()  # 第一层用ReLU
    def forward(self, x):
        z1 = self.linear1(x)# 第一层：线性变换 + ReLU激活
        a1 = self.relu(z1)
        z2 = self.linear2(a1)# 第二层：线性变换 + Sigmoid激活
        a2 = torch.sigmoid(z2)
        z3 = self.output(a2)# 输出层：线性变换 + Softmax激活
        output = F.softmax(z3, dim=1)
        return output
# 获取输入输出维度
input_dim = X.shape[1]  # 20
output_dim = len(y.unique())  # 3
# 实例化模型
torch.random.manual_seed(420)
net= Model(in_features=input_dim, out_features=output_dim)
# 前向传播
print(net.forward(X))