from model import MainNet, LTE, SearchTransfer

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.EDcoder import Decoder, FEncoder




class TTSR(nn.Module):
    def __init__(self, args):
        super(TTSR, self).__init__()
        self.args = args
        self.num_res_blocks = list( map(int, args.num_res_blocks.split('+')) )

        self.MainNet = MainNet.MainNet(num_res_blocks=self.num_res_blocks, n_feats=args.n_feats,
            res_scale=args.res_scale)
        self.LTE      = LTE.LTE(requires_grad=True)
        self.SearchTransfer = SearchTransfer.SearchTransfer()
        self.decoder = Decoder()


    def forward(self, lr=None, lrsr=None, ref_1=None, refsr_1=None, sr=None,ref_2=None,refsr_2=None,val = False):
        if (type(sr) != type(None)):
            ### used in transferal perceptual loss
            self.LTE_copy.load_state_dict(self.LTE.state_dict())
            sr_lv1, sr_lv2, sr_lv3 = self.LTE_copy(sr)
            return sr_lv1, sr_lv2, sr_lv3

        lrsr_list,S,T ,ref= self.forward_features(lr,ref_1,refsr_1)


        sr = self.MainNet(lrsr_list,S,T,ref)
        sr_result = self.decoder(sr)
        return sr_result

    def forward_features(self, course,ref,ref_sr):
        out_T = list()
        out_S = list()
        course = course
        ref = ref
        lrsr_lv1, lrsr_lv2, lrsr_lv3,lrsr_lv4 = self.LTE(course)  # lrsr代表先降采样再上采样。LTE纹理特征提取器。准确而适当的纹理信息有助于生成SR图像。
        ref_lv1, ref_lv2, ref_lv3,ref_lv4 = self.LTE(ref)  # ref参考图像。
        ref_sr_lv1,ref_sr_lv2,ref_sr_lv3,ref_sr_lv4 = self.LTE(ref_sr)

        # S, T_lv3 = self.SearchTransfer(lrsr_lv3, ref_lv3, ref_lv1, ref_lv2, ref_lv3)

        lrsr_list = [lrsr_lv1, lrsr_lv2, lrsr_lv3,lrsr_lv4]
        ref_list = [ref_lv1, ref_lv2, ref_lv3,ref_lv4]
        ref_sr_list = [ref_sr_lv1,ref_sr_lv2,ref_sr_lv3,ref_sr_lv4]
        # x = lrsr_list - ref_list
        for i in range(4):
            S,T = self.SearchTransfer(lrsr_list[i] - ref_list[i])
            out_T.append(T)
            out_S.append(S)
        return lrsr_list,out_S, out_T,ref_sr_list