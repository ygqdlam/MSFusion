import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class LTE(torch.nn.Module):
    def __init__(self, requires_grad=True, rgb_range=1):
        super(LTE, self).__init__()

        ### use vgg19 weights to initialize
        vgg_pretrained_features = models.vgg19(pretrained=True).features

        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()

        ### 改变通道
        self.slice1.add_module(str(0), nn.Conv2d(4, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)))
        for x in range(1, 5):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(5, 10):
            self.slice2.add_module(str(x-2), vgg_pretrained_features[x])

        self.slice3.add_module(str(10), vgg_pretrained_features[7])
        self.slice3.add_module(str(11), vgg_pretrained_features[8])
        self.slice3.add_module(str(12), vgg_pretrained_features[7])
        self.slice3.add_module(str(13), vgg_pretrained_features[8])
        self.slice3.add_module(str(14), vgg_pretrained_features[9])

        self.slice4.add_module(str(15), vgg_pretrained_features[7])
        self.slice4.add_module(str(16), vgg_pretrained_features[8])
        self.slice4.add_module(str(17), vgg_pretrained_features[7])
        self.slice4.add_module(str(18), vgg_pretrained_features[8])
        self.slice4.add_module(str(19), vgg_pretrained_features[18])

        if not requires_grad:
            for param in self.slice1.parameters():
                param.requires_grad = requires_grad
            for param in self.slice2.parameters():
                param.requires_grad = requires_grad
            for param in self.slice3.parameters():
                param.requires_grad = requires_grad
            for param in self.slice4.parameters():
                param.requires_grad = requires_grad

    def forward(self, x):
        x = self.slice1(x)
        x_lv1 = x
        x = self.slice2(x)
        x_lv2 = x
        x = self.slice3(x)
        x_lv3 = x
        x = self.slice4(x)
        x_lv4 = x
        return x_lv1, x_lv2, x_lv3,x_lv4

if __name__ == '__main__':
    model = LTE()
    x = torch.ones(1, 4, 144, 144)
    out = model(x)
    n_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad)  # n_params参数总数，requires_grad判断输入是否需要保存梯度

    print(out[0].shape)
    print(out[1].shape)
    print(out[2].shape)
    print(out[3].shape)
    print(n_params)
