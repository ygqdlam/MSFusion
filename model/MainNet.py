import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, Sequential, Conv2d, ReLU,AdaptiveMaxPool2d, AdaptiveAvgPool2d, \
    NLLLoss, BCELoss, CrossEntropyLoss, AvgPool2d, MaxPool2d, Parameter, Linear, Sigmoid, Softmax, Dropout, Embedding
from model.normalization import SwitchNorm2d

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(nn.Conv2d(in_planes, in_planes // 16, 1, bias=False),
                                nn.ReLU(),
                                nn.Conv2d(in_planes // 16, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """
    def __init__(self, scale, num_feat, num_out_ch):
        self.num_feat = num_feat
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)




class PAM_Module(Module):
    """ Position attention module"""
    #Ref from SAGAN
    def __init__(self, in_dim):
        super(PAM_Module, self).__init__()
        self.chanel_in = in_dim

        self.query_conv = Conv2d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.key_conv = Conv2d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.value_conv = Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = Parameter(torch.zeros(1))

        self.softmax = Softmax(dim=-1)
    def forward(self, x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X (HxW) X (HxW)
        """
        m_batchsize, C, height, width = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, width*height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width*height)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(m_batchsize, -1, width*height)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, height, width)

        out = self.gamma*out + x
        return out

def conv1x1(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1,
                     stride=stride, padding=0, bias=True)


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3,
                     stride=stride, padding=1, bias=True)



class MainNet(nn.Module):
    def __init__(self, num_res_blocks, n_feats, res_scale):
        super(MainNet, self).__init__()
        ### stage11
        self.conv11_tail = conv3x3(256 + 128, 128)

        self.ps01 = nn.PixelShuffle(2)
        self.conv01 = conv3x3(128, 128 * 4)

        ### subpixel 1 -> 2
        self.conv12 = conv3x3(128, 128 * 4)
        self.ps12 = nn.PixelShuffle(2)
        self.conv22_tail = conv3x3(256 + 128, 128)

        ### subpixel 2 -> 3
        self.conv23 = conv3x3(128, 64 * 4)
        self.ps23 = nn.PixelShuffle(2)
        self.conv33_tail = conv3x3(128 + 64, n_feats)

        self.UP4 = PAM_Module(256 + 128)
        self.UP3 = PAM_Module(256 + 128)
        self.UP2 = PAM_Module(128 + 64)

        self.upsample1 = UpsampleOneStep(2, 64 , 16)

        self.switch4 = SwitchNorm2d(128)
        self.switch3 = SwitchNorm2d(128)
        self.switch2 = SwitchNorm2d(64)
        self.con41 = conv3x3(128, 64 * 4)
        self.con42 = conv3x3(128, 64 * 4)
        self.con31 = conv3x3(128, 64 * 4)
        self.con32 = conv3x3(128, 64 * 4)
        self.con21 = conv3x3(64, 4 * 4)
        self.con22 = conv3x3(64, 4 * 4)

        self.sa2_up = SpatialAttention()
        self.sa2_down = SpatialAttention()
        self.sa1_up = SpatialAttention()
        self.sa1_down = SpatialAttention()
        self.sa0_up = SpatialAttention()
        self.sa0_down = SpatialAttention()
    def forward(self, x, S=None, T=None, ref=None):
        ### shallow feature extraction  提取LR的细节特征。
        # stage0,stage1,stage2,stage3 = x[0],x[1],x[2],x[3]
        # stage3 = T[3]
        # stage3 = self.conv128256(stage3)
        # x11 = F.relu(self.ps02(stage3))
        ### soft-attention
        x11 = T[3] + ref[3]
        x11_S = T[3] * S[3]
        x11 = x11 + x11_S
        x11 = self.conv01(x11)
        x11 = F.relu(self.ps01(x11))

        ref2 = self.switch4(ref[2])
        lr2 = T[2] + ref[2]
        lr2_S = T[2]  * S[2]
        lr2 = lr2 + lr2_S
        ref2_up = self.con41(ref2)
        ref2_down = self.con42(ref2)
        lr2 = self.sa2_up(ref2_up) * lr2
        x11 = self.sa2_down(ref2_down) * x11

        x11_res = self.UP4(torch.cat((x11,lr2,ref[2]), dim=1))
        x11_res = self.conv11_tail(x11_res)
        x11 = x11 + x11_res

        x22 = x11
        x22 = self.conv12(x22)
        x22 = F.relu(self.ps12(x22))

        ref1 = self.switch3(ref[1])
        lr1 = T[1] + ref[1]
        lr1_S = T[1] * S[1]
        lr1 = lr1 + lr1_S
        ref1_up = self.con31(ref1)
        ref1_down = self.con32(ref1)
        lr1 = self.sa1_up(ref1_up) * lr1
        x22 = self.sa1_down(ref1_down) * x22

        x22_res = self.UP3(torch.cat((x22,lr1,ref[1]), dim=1))
        x22_res = self.conv22_tail(x22_res)
        x22 = x22 + x22_res

        x33 = self.conv23(x22)
        x33 = F.relu(self.ps23(x33))

        ref0 = self.switch2(ref[0])
        lr0 = T[0] + ref[0]
        lr0_S = T[0]  * S[0]
        lr0 = lr0 + lr0_S
        ref0_up = self.con21(ref0)
        ref0_down = self.con22(ref0)
        lr0 = self.sa1_up(ref0_up) * lr0
        x33 = self.sa1_down(ref0_down) * x33

        x33_res = self.UP2(torch.cat((x33,lr0,ref[0]), dim=1))
        x33_res = self.conv33_tail(x33_res)
        x33 = x33 + x33_res
        x33 = self.upsample1(x33)
        return x33
