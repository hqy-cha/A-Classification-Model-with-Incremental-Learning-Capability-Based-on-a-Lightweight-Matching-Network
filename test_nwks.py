import torch
from tqdm import tqdm
import os
import numpy as np
from scipy import stats

import sample
import util
import fewcls
import time


def examine(net, data_dir, num_sample, n_way, k_shot, q_query):
    net.eval()
    correct = 0
    total_time = 0.0
    inference_times = []

    dataset = util.getfilepath(data_dir)
    with torch.no_grad():
        for _ in tqdm(range(num_sample), ncols=50):
            tmp = sample.sample(dataset, n_way, k_shot, q_query)
            x_centers = []
            x_queries = []
            y_labels = []

            # 计时开始
            start_time = time.time()

            for i, v1 in enumerate(tmp):
                x_shots = []
                for v2 in v1[:k_shot]:
                    x_shots.append(util.process_image(v2, 'test'))
                x_shots = torch.stack(x_shots).to(device)
                x_shots = net(x_shots)
                x_centers.append(torch.mean(x_shots, dim=0, keepdim=True))

                for v2 in v1[k_shot:]:
                    x_queries.append(util.process_image(v2, 'test'))
                    y_labels.append(i)

            x_centers = torch.cat(x_centers)
            x_queries = torch.stack(x_queries).to(device)
            x_queries = net(x_queries)

            outputs = fewcls.compute_similar(x_centers, x_queries)
            preds = torch.argmax(outputs, dim=-1).cpu().numpy()  # ✅ 添加 .cpu()
            correct += np.sum(np.array(y_labels) == preds)

            # 计时结束
            end_time = time.time()
            inference_time = end_time - start_time
            inference_times.append(inference_time)

    res = correct / (num_sample * n_way * q_query)
    avg_inference_time = np.mean(inference_times) * 1000  # 转为毫秒
    fps = 1.0 / avg_inference_time * 1000  # 每秒处理多少张图

    return res, avg_inference_time, fps




if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--net', type=str, default='mpncovresnet8dc', help='network name')
    parser.add_argument('--nway', type=int, default=7, help='support set - n ways')
    parser.add_argument('--kshot', type=int, default=5, help='support set - k shots')
    arg = parser.parse_args()
    net_name = arg.net
    net = None

    if net_name == 'mpncovresnet8dc':
        from models import MPNCOVResNet8DC
        net = MPNCOVResNet8DC.mpncovresnet8dc()
    elif net_name == 'resnet8':
        from models import ResNet8
        net = ResNet8.resnet8()
    elif net_name == 'mpncovresnet8':
        from models import MPNCOVResNet8
        net = MPNCOVResNet8.mpncovresnet8()
    elif net_name == 'cbpresnet8':
        from models import CBPResNet8
        net = CBPResNet8.cbpresnet8()
    elif net_name == 'cbamresnet8':
        from models import CBAMResNet8
        net = CBAMResNet8.cbamresnet8()
    elif net_name == 'sanet':
        from models import SANet
        net = SANet.mbv2_sa()
    elif net_name == 'mobilenetxt':
        from models import MobileNetXt
        net = MobileNetXt.mobilenext()
    elif net_name == 'mpncovresnet50':
        from models import MPNCOVResNet50
        net = MPNCOVResNet50.mpncovresnet50()
    elif net_name == 'lcnet':
        from models import LCNet
        net = LCNet.lcnet_baseline()
    elif net_name == 'ghostnet':
        from models import GhostNet
        net = GhostNet.ghostnet()
    elif net_name == 'canet':
        from models import CANet
        net = CANet.mbv2_ca()
    elif net_name == 'resnet8':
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
    elif net_name == 'mpncovresnet12':
        from models import MPNCOVResNet12
        net = MPNCOVResNet12.mpncovresnet12()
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
    elif net_name == 'mnasnet':
        from models import MnasNet
        net = MnasNet.MnasNet()
    elif net_name == 'densenet121':
        from models import DenseNet121
        net = DenseNet121.densenet121()


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(os.path.join('./save/{}.pth'.format(net_name)), map_location=device)
    net.load_state_dict(state_dict)
    net.to(device)

    accs = []
    inference_times = []

    for i in range(10):
        acc, avg_time_ms, fps = examine(net, './dataset/test', 100, arg.nway, arg.kshot, 1)
        print(f"Accuracy: {acc:.4f}, Inference Time: {avg_time_ms:.4f} ms, FPS: {fps:.2f}")
        accs.append(acc)
        inference_times.append(avg_time_ms)

    avg_acc = np.mean(accs)
    std_acc = stats.sem(accs)
    avg_time = np.mean(inference_times)

    print(f"\n{net_name}")
    print(f"Average Accuracy: {avg_acc:.4f} ± {1.96 * std_acc:.4f}")
    print(f"Average Inference Time: {avg_time:.4f} ms")
    print(f"Average FPS: {1000 / avg_time:.2f}")

    with open(f'{arg.nway}way{arg.kshot}shot_results.txt', 'a') as tf:
        tf.write(f'{net_name}\t{avg_acc}\t{1.96 * std_acc}\t{avg_time:.4f}\t{1000 / avg_time:.2f}\n')
