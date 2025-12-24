import torch
import torch.optim as optim
import torch.nn as nn
import os
from torch.utils.tensorboard import SummaryWriter
# 添加以下导入
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import sample
import util
import fewcls

"""
因为在 few-shot 学习中，“支持集” 是临时的、任务级别的，而非固定存储的集合。每次推理（测试）时，
会根据当前任务（包含新类别）动态构建支持集并计算原型，而不是将新类别提前 “写入” 某个静态集合。这正是代码的设计意图：
通过sample.sample动态引入新类别，通过x_centers动态计算原型，从而实现新增类别的识别。
"""


def train(net, net_name, optimizer, scheduler, criterion, data_dir, itera_size, n_way, k_shot, q_query):

    net.train()
    criterion = criterion.cuda()
    net = net.cuda()

    # 初始化TensorBoard writer
    writer = SummaryWriter(log_dir=f'./runs/{net_name}')

    dataset = util.getfilepath(data_dir)
    # 开始训练迭代循环，总共进行itera_size次迭代
    for it in range(itera_size):
        # 从数据集中采样生成一个few-shot任务
        # 返回结构: [[class1_samples], [class2_samples], ...]
        # 每个class_samples包含k_shot个支持样本和q_query个查询样本
        tmp = sample.sample(dataset, n_way, k_shot, q_query)
        # 存储每个类别的原型特征向量(支持样本特征的均值)
        x_centers = []
        # 存储所有查询样本的特征向量
        x_queries = []
        for v1 in tmp:  # 遍历每个类别
            x_shots = []
            for v2 in v1[:k_shot]:  # 取前k_shot个样本作为支持集
                x_shots.append(util.process_image(v2, 'train'))  # 处理图像
            x_shots = torch.stack(x_shots).cuda()
            x_shots = net(x_shots)  # 提取特征
            x_centers.append(torch.mean(x_shots, dim=0, keepdim=True))  # 计算原型

            for v2 in v1[k_shot:]:  # 取后面的样本作为查询集
                x_queries.append(util.process_image(v2, 'train'))
        # 将所有类别的原型向量连接成一个张量
        x_centers = torch.cat(x_centers)
        # 将查询样本堆叠成批次并转移到GPU
        x_queries = torch.stack(x_queries).cuda()
        # 通过神经网络提取查询样本的特征表示
        x_queries = net(x_queries)

        x_centers = x_centers.cuda()
        x_queries = x_queries.cuda()
        # 计算查询样本与各类别原型之间的相似度
        # 输出是一个矩阵，形状为[查询样本数, 类别数]
        outputs = fewcls.compute_similar(x_centers, x_queries)
        # 构建真实标签
        # 例如：对于3-way 5-shot任务，标签为[0,0,0,0,0,1,1,1,1,1,2,2,2,2,2]
        y_labels = []
        for i in range(n_way):  # 遍历每个类别
            for _ in range(q_query):  # 每个类别有q_query个查询样本
                y_labels.append(i)  # 为这些查询样本分配类别标签
        y_labels = torch.Tensor(y_labels).long().cuda()
        loss = criterion(outputs, y_labels)
        if it % 50 == 0:
            print(f"Iteration {it}, Loss: {loss.item()}")
            os.makedirs('./save', exist_ok=True)
            model_out_path = os.path.join('./save/{}.pth'.format(net_name))
            torch.save(net.state_dict(), model_out_path)

        # 在train函数内部，找到这段代码（大约在第80行左右）
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # 在这段代码后添加
        scheduler.step()  # 更新学习率
        if it % 50 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Learning Rate: {current_lr:.6f}")
        # 记录损失值到TensorBoard
        writer.add_scalar('Training Loss', loss.item(), it)

        os.makedirs('./save', exist_ok=True)
        model_out_path = os.path.join('./save/{}.pth'.format(net_name))
        torch.save(net.state_dict(), model_out_path)

    # 关闭writer
    writer.close()


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--net', type=str, default='resnet8', help='network name')
    arg = parser.parse_args()
    net_name = arg.net
    net = None

    if net_name == 'resnet8':
        from models import ResNet8
        net = ResNet8.resnet8()
    elif net_name == 'mpncovresnet8':
        from models import MPNCOVResNet8
        net = MPNCOVResNet8.mpncovresnet8()
    elif net_name == 'cbpresnet8':
        from models import CBPResNet8
        net = CBPResNet8.cbpresnet8()
    elif net_name == 'resnet8fpn':
        from models import ResNet8FPN
        net = ResNet8FPN.resnet8fpn()
    elif net_name == 'resnest':
        from models import ResNeSt

        net = ResNeSt.resnest()
    elif net_name == 'sanet':
        from models import SANet

        net = SANet.mbv2_sa()
    # elif net_name == 'mobilenetxt':
    #     from models import MobileNetXt
    #     net = MobileNetXt.mobilenext()
    # elif net_name == 'tripletnet':
    #    from models import TripletNet
    #   net = TripletNet.mbv2_triplet()
    elif net_name == 'lcnet':
        from models import LCNet

        net = LCNet.lcnet_baseline()
    elif net_name == 'ghostnet':
        from models import GhostNet

        net = GhostNet.ghostnet()
    elif net_name == 'canet':
        from models import CANet

        net = CANet.mbv2_ca()
    elif net_name == 'resnet8dc':
        from models import ResNet8

        net = ResNet8.resnet8()

    elif net_name == 'mobilenetv1':
        from models import MobileNetV1

        net = MobileNetV1.MobileNetV1()
    elif net_name == 'mobilenetv2':
        from models import MobileNetV2

        net = MobileNetV2.MobileNetV2()
    elif net_name == 'mobilenetv3_small':
        from models import MobileNetV3

        net = MobileNetV3.MobileNetV3_Small()
    #elif net_name == 'mobilenetv3_large':
    #    from models import MobileNetV3

    #    net = MobileNetV3.MobileNetV3_Large()
    elif net_name == 'squeezenet':
        from models import SqueezeNet

        net = SqueezeNet.SqueezeNet()
    elif net_name == 'xception':
        from models import Xception

        net = Xception.Xception()
    elif net_name == 'inceptionv1':
        from models import InceptionV1

        net = InceptionV1.InceptionV1()
    elif net_name == 'inceptionv2':
        from models import InceptionV2

        net = InceptionV2.InceptionV2()
    elif net_name == 'inceptionv3':
        from models import InceptionV3

        net = InceptionV3.InceptionV3()
    elif net_name == 'inceptionv4':
        from models import InceptionV4

        net = InceptionV4.InceptionV4()
    elif net_name == 'efficientnet_b0':
        from models import EfficientNet

        net = EfficientNet.EfficientNet('efficientnet_b0')
    elif net_name == 'efficientnet_b1':
        from models import EfficientNet

        net = EfficientNet.EfficientNet('efficientnet_b1')
    elif net_name == 'shufflenet':
        from models import ShuffleNet

        net = ShuffleNet.ShuffleNet()
    elif net_name == 'shufflenetv2':
        from models import ShuffleNetV2

        net = ShuffleNetV2.ShuffleNetV2()
    elif net_name == 'mpncovresnet12':
        from models import MPNCOVResNet12
        net = MPNCOVResNet12.mpncovresnet12()
    elif net_name == 'mpncovresnet8dc':
        from models import MPNCOVResNet8DC
        net = MPNCOVResNet8DC.mpncovresnet8dc()

    # 使用AdamW优化器
    #optimizer = optim.AdamW(net.parameters(), lr=0.0001, weight_decay=0.01)
    optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    #optimizer = optim.Adam((net.parameters()), lr=0.0001)
    # 使用带预热的余弦退火调度器
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=1000, T_mult=1, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    train(net, net_name, optimizer, scheduler, criterion, './dataset/train/', 10000, 7, 5, 5)
