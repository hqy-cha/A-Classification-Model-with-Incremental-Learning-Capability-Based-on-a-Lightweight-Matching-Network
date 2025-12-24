# MPNCOVResNet8.py
import torch
import torch.nn as nn
import torchvision
from models.representation.MPNCOV import MPNCOV

__all__ = ['MPNCOVResNet8', 'mpncovresnet8dc']


def conv3x3(in_planes, out_planes):
    return nn.Conv2d(in_planes, out_planes, 3, padding=1, bias=False)


def conv1x1(in_planes, out_planes):
    return nn.Conv2d(in_planes, out_planes, 1, bias=False)


def norm_layer(planes):
    return nn.BatchNorm2d(planes)


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = norm_layer(in_channels)
        self.bn2 = norm_layer(out_channels)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x


class Block(nn.Module):
    def __init__(self, inplanes, planes, downsample, use_ds_conv=False):
        super().__init__()
        self.relu = nn.LeakyReLU(0.1)
        self.use_ds_conv = use_ds_conv

        if use_ds_conv:
            # 使用深度可分离卷积
            self.conv1 = DepthwiseSeparableConv(inplanes, planes)
            self.conv2 = DepthwiseSeparableConv(planes, planes)
        else:
            # 保持标准卷积
            self.conv1 = conv3x3(inplanes, planes)
            self.bn1 = norm_layer(planes)
            self.conv2 = conv3x3(planes, planes)
            self.bn2 = norm_layer(planes)

        self.downsample = downsample
        self.maxpool = nn.MaxPool2d(2)

    def forward(self, x):
        if self.use_ds_conv:
            out = self.conv1(x)
            out = self.conv2(out)
        else:
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.bn2(out)

        identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        out = self.maxpool(out)

        return out


class MPNCOVResNet(nn.Module):
    def __init__(self, channels=[64, 128, 256, 512], use_ds_conv_layers=[4]):
        """
        Args:
            use_ds_conv_layers: 哪些层使用深度可分离卷积 [1,2,3,4]对应4个阶段
        """
        super(MPNCOVResNet, self).__init__()
        self.inplanes = 3

        # 配置哪些层使用深度可分离卷积
        self.layer1 = self._make_layer(channels[0], use_ds_conv=(1 in use_ds_conv_layers))
        self.layer2 = self._make_layer(channels[1], use_ds_conv=(2 in use_ds_conv_layers))
        self.layer3 = self._make_layer(channels[2], use_ds_conv=(3 in use_ds_conv_layers))
        self.layer4 = self._make_layer(channels[3], use_ds_conv=(4 in use_ds_conv_layers))

        # MPNCOV组件
        self.layer_reduce = nn.Conv2d(channels[3], 256, kernel_size=1, stride=1, padding=0, bias=False)
        self.layer_reduce_bn = nn.BatchNorm2d(256)
        self.layer_reduce_relu = nn.ReLU(inplace=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes, use_ds_conv=False):
        downsample = nn.Sequential(
            conv1x1(self.inplanes, planes),
            norm_layer(planes),
        )
        block = Block(self.inplanes, planes, downsample, use_ds_conv=use_ds_conv)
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
        if len(x.shape) > 2:
            x = x.view(x.size(0), -1)
        return x


def MPNCOVResNet8DC():
    """只在后1层使用深度可分离卷积"""
    return MPNCOVResNet([64, 128, 256, 512], use_ds_conv_layers=[4])


def mpncovresnet8dc():
    return MPNCOVResNet8DC()  # 默认使用部分替换


if __name__ == '__main__':
    # 测试模型
    model = mpncovresnet8dc()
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
