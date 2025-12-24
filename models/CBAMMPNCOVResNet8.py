# MPNCOVResNet8.py
import torch
import torch.nn as nn
import torchvision
from models.representation.MPNCOV import MPNCOV
from models.attention.CBAM import CBAMBlock

__all__ = ['CBAMMPNCOVResNet8', 'cbammpncovresnet8']


def conv3x3(in_planes, out_planes):
    return nn.Conv2d(in_planes, out_planes, 3, padding=1, bias=False)


def conv1x1(in_planes, out_planes):
    return nn.Conv2d(in_planes, out_planes, 1, bias=False)


def norm_layer(planes):
    return nn.BatchNorm2d(planes)


class Block(nn.Module):
    def __init__(self, inplanes, planes, downsample):
        super().__init__()

        self.relu = nn.LeakyReLU(0.1)

        self.conv1 = conv3x3(inplanes, planes)
        self.bn1 = norm_layer(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)

        self.downsample = downsample
        self.maxpool = nn.MaxPool2d(2)

        # 添加CBAM模块
        self.cbam = CBAMBlock(channel=planes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 应用CBAM注意力机制
        out = self.cbam(out)

        identity = self.downsample(x)
        out += identity
        out = self.relu(out)

        out = self.maxpool(out)

        return out


class CBAMMPNCOVResNet(nn.Module):
    def __init__(self, channels=[64, 128, 256, 512]):
        super(CBAMMPNCOVResNet, self).__init__()

        self.inplanes = 3

        self.layer1 = self._make_layer(channels[0])
        self.layer2 = self._make_layer(channels[1])
        self.layer3 = self._make_layer(channels[2])
        self.layer4 = self._make_layer(channels[3])

        # MPNCOV组件
        # ResNet8输出通道为512，这里将通道数缩减到256
        self.layer_reduce = nn.Conv2d(channels[3], 256, kernel_size=1, stride=1, padding=0, bias=False)
        self.layer_reduce_bn = nn.BatchNorm2d(256)
        self.layer_reduce_relu = nn.ReLU(inplace=True)

        # 注意：这里不添加全连接层，因为few-shot学习不需要固定的分类层

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes):
        downsample = nn.Sequential(
            conv1x1(self.inplanes, planes),
            norm_layer(planes),
        )
        block = Block(self.inplanes, planes, downsample)
        self.inplanes = planes
        return block

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # MPNCOV处理
        x = self.layer_reduce(x)
        x = self.layer_reduce_bn(x)
        x = self.layer_reduce_relu(x)

        # 应用MPNCOV模块
        mpn_cov = MPNCOV(iterNum=5, is_sqrt=True, is_vec=True, input_dim=256, dimension_reduction=None)
        x = mpn_cov(x)
        # 输出形状: [B, 32896] (256*(256+1)/2)
        if len(x.shape) > 2:
            x = x.view(x.size(0), -1)
        return x


def CBAMMPNCOVResNet8():
    return CBAMMPNCOVResNet([64, 128, 256, 512])


def cbammpncovresnet8():
    return CBAMMPNCOVResNet8()


if __name__ == '__main__':
    # 测试模型
    model = CBAMMPNCOVResNet8()
    print(model)

    # 测试输入输出
    input = torch.randn(1, 3, 224, 224)
    out = model(input)
    print("输入形状:", input.shape)
    print("输出形状:", out.shape)

    # 参数统计
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数数量: {total_params:,}")

    # 测试不同尺寸输入
    input_112 = torch.randn(1, 3, 112, 112)
    out_112 = model(input_112)
    print("112×112输入输出形状:", out_112.shape)
