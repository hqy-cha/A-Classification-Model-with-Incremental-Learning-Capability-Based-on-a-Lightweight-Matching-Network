import torch.nn as nn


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

    def forward(self, x):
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



# 添加FPN模块
class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(FPN, self).__init__()
        # 横向连接，用于将每个阶段的特征图通道数统一
        self.lateral_convs = nn.ModuleList()
        # 用于上采样后特征融合
        self.output_convs = nn.ModuleList()

        for in_channels in in_channels_list:
            lateral_conv = nn.Conv2d(in_channels, out_channels, 1)
            output_conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)

            self.lateral_convs.append(lateral_conv)
            self.output_convs.append(output_conv)

        # 用于上采样的卷积
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

    def forward(self, inputs):
        # inputs是从ResNet不同阶段提取的特征图列表
        # 从最高层开始处理
        laterals = [
            lateral_conv(inputs[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # 自顶向下路径和横向连接
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] += self.upsample(laterals[i + 1])

        # 输出特征图
        outputs = [
            output_conv(laterals[i])
            for i, output_conv in enumerate(self.output_convs)
        ]

        return outputs


class ResNet8FPN(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.inplanes = 3

        self.layer1 = self._make_layer(channels[0])
        self.layer2 = self._make_layer(channels[1])
        self.layer3 = self._make_layer(channels[2])
        self.layer4 = self._make_layer(channels[3])

        # 添加FPN模块
        self.fpn = FPN([channels[0], channels[1], channels[2], channels[3]], channels[0])

        self.out_dim = channels[0]  # FPN输出通道数

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='leaky_relu')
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
        # 保存每个阶段的特征图
        features = []
        x = self.layer1(x)
        features.append(x)
        x = self.layer2(x)
        features.append(x)
        x = self.layer3(x)
        features.append(x)
        x = self.layer4(x)
        features.append(x)

        # 应用FPN
        fpn_features = self.fpn(features)

        # 使用最高分辨率的特征图进行全局平均池化
        x = fpn_features[0]
        x = x.view(x.shape[0], x.shape[1], -1).mean(dim=2)
        return x


def resnet8fpn():
    return ResNet8FPN([64, 128, 256, 512])


if __name__ == '__main__':
    model = resnet8fpn()
    import torch

    x = torch.ones([1, 3, 224, 224])
    y = model(x)
    print(y.shape)

    from fvcore.nn import FlopCountAnalysis, parameter_count_table

    tensor = (torch.rand(1, 3, 112, 112),)
    flops = FlopCountAnalysis(model, tensor)
    print("FLOPs: {:.2e}".format(flops.total()))
    print(parameter_count_table(model))