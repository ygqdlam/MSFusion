import sys
import logging
import csv
from pathlib import Path
import rasterio
rasterio.log.setLevel(logging.ERROR)

import torch
import torch.nn as nn
import numpy as np
import imageio
from metrics import ssim
from metrics import psnr

def make_tuple(x):
    if isinstance(x, int):
        return x, x
    if isinstance(x, list) and len(x) == 1:
        return x[0], x[0]
    return x


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
class AveragePsnrAndSsim(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.sum += val
        self.count += n

    def avg(self):
        return self.sum / self.count

def get_logger(logpath=None):       #Console日志
    logpath = 'out/out.log'
    logger = logging.getLogger(logpath)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        if logpath is not None:
            logger.setLevel(logging.INFO)

            # 输出文件
            file_handle = logging.FileHandler(logpath)
            # 控制台打印
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(logging.Formatter('%(message)s'))
            logger.addHandler(console_handler)
            logger.addHandler(file_handle)

        else:
            logging.basicConfig(
                                level=logging.INFO ,
                                # format='%(asctime)s %(filename)s[line:%(lineno)d]  %(levelname)s %(message)s',
                                # datefmt='%a, %d %b %Y %H:%M:%S',
                                filename='out/out.log',
                                filemode='w')

            logger.setLevel(logging.INFO)
            # logging.getLogger('matplotlib').setLevel(logging.WARNING)
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(logging.Formatter('%(message)s'))
            logger.addHandler(stream_handler)
    return logger


def save_checkpoint(model, optimizer, path):
    if path.exists():
        path.unlink()
    model = model.module if isinstance(model, nn.DataParallel) else model
    state = {'state_dict': model.state_dict()}
    if optimizer:
        state = {'state_dict': model.state_dict(),
                 'optim_dict': optimizer.state_dict()}
    if isinstance(path, Path):
        torch.save(state, str(path.resolve()))
    else:
        torch.save(state, str(path.resolve()))


def load_checkpoint(checkpoint, model, optimizer=None, map_location=None):
    if not checkpoint.exists():
        raise FileNotFoundError(f"File doesn't exist {checkpoint}")
    state = torch.load(checkpoint, map_location=map_location)
    if isinstance(model, nn.DataParallel):
        model = model.module
    model.load_state_dict(state['state_dict'])

    if optimizer:
        optimizer.load_state_dict(state['optim_dict'])
    return state


def log_csv(filepath, values, header=None, multirows=False):
    empty = False
    if not filepath.exists():
        filepath.touch()
        empty = True

    with open(filepath, 'a') as file:
        writer = csv.writer(file)
        if empty and header:
            writer.writerow(header)
        if multirows:
            writer.writerows(values)
        else:
            writer.writerow(values)


def load_pretrained(model, pretrained, requires_grad=False):
    if isinstance(model, nn.DataParallel):
        model = model.module
    model_dict = model.state_dict()
    pretrained_dict = torch.load(pretrained)['state_dict']
    # 1. filter out unnecessary keys
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
    # 2. overwrite entries in the existing state dict
    model_dict.update(pretrained_dict)
    # 3. load the new state dict
    model.load_state_dict(model_dict)
    if not requires_grad:
        for param in model.parameters():
            param.requires_grad = False


def save_array_as_tif(matrix, path, profile=None, prototype=None):
    assert matrix.ndim == 2 or matrix.ndim == 3
    if prototype:
        with rasterio.open(str(prototype)) as src:
            profile = src.profile
    with rasterio.open(path, mode='w', **profile) as dst:
        if matrix.ndim == 3:
            for i in range(matrix.shape[0]):
                dst.write(matrix[i], i + 1)
        else:
            dst.write(matrix, 1)
    # np_transpose = np.ascontiguousarray(matrix.transpose((1, 2, 0)))
    # # tifffile.imsave(path, np_transpose[:, :, 0:4])
    # imageio.imwrite(path, np_transpose[:, :, 0:4])

def calc_psnr_and_ssim(sr, hr):
    ### args:
        # sr: pytorch tensor, range [-1, 1]
        # hr: pytorch tensor, range [-1, 1]

    ### prepare data
    # sr = (sr+1.) * 127.5
    # hr = (hr+1.) * 127.5
    pixel_value_scale = 10000
    sr = sr * pixel_value_scale
    hr = hr * pixel_value_scale

    #if (sr.size() != hr.size()):
    #    h_min = min(sr.size(2), hr.size(2))
    #    w_min = min(sr.size(3), hr.size(3))
    #    sr = sr[:, :, :h_min, :w_min]
    #    hr = hr[:, :, :h_min, :w_min]

    img1 = np.transpose(sr.squeeze().round().cpu().numpy(), (1,2,0))
    img2 = np.transpose(hr.squeeze().round().cpu().numpy(), (1,2,0))




    #img1 = np.transpose(sr, (1,2,0))
    #img2 = np.transpose(hr, (1,2,0))

    PSNR = psnr(img2, img1)
    SSIM = ssim(img2, img1)


    return PSNR, SSIM

def test_calc_psnr_and_ssim(sr, hr):
    ### args:
        # sr: pytorch tensor, range [-1, 1]
        # hr: pytorch tensor, range [-1, 1]

    ### prepare data
    # sr = (sr+1.) * 127.5
    # hr = (hr+1.) * 127.5
    pixel_value_scale = 10000
    sr = sr * pixel_value_scale
    hr = hr * pixel_value_scale

    #if (sr.size() != hr.size()):
    #    h_min = min(sr.size(2), hr.size(2))
    #    w_min = min(sr.size(3), hr.size(3))
    #    sr = sr[:, :, :h_min, :w_min]
    #    hr = hr[:, :, :h_min, :w_min]

    img1 = np.transpose(sr, (1,2,0))
    img2 = np.transpose(hr, (1,2,0))

    PSNR = psnr(img2, img1)
    SSIM = ssim(img2, img1)

    return PSNR, SSIM
