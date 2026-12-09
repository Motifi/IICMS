import numpy as np
import math
import torch
from utils.numpy_torch import as_tensor

def check(input):
    return as_tensor(input)

def get_gard_norm(it):
    sum_grad = 0
    for x in it:
        if x.grad is None:
            continue
        sum_grad += x.grad.norm() ** 2
    return math.sqrt(sum_grad)

def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr):
    lr = initial_lr - initial_lr * (epoch / float(total_num_epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def huber_loss(e, d):
    magnitude = e.abs()
    quadratic = magnitude.clamp(max=d)
    return 0.5 * quadratic.square() + d * (magnitude - quadratic)

def mse_loss(e):
    return e ** 2 / 2

def get_shape_from_obs_space(obs_space):
    if obs_space.__class__.__name__ == 'Box':
        obs_shape = obs_space.shape
    elif obs_space.__class__.__name__ == 'list':
        obs_shape = obs_space
    else:
        raise NotImplementedError
    return obs_shape

def get_shape_from_act_space(act_space):
    if act_space.__class__.__name__ == 'Discrete':
        act_shape = 1
    elif act_space.__class__.__name__ == 'MultiDiscrete':
        act_shape = len(act_space.nvec)
    elif act_space.__class__.__name__ == 'Box':
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == 'MultiBinary':
        act_shape = act_space.shape[0]
    else:
        act_shape = act_space[0].shape[0] + 1
    return act_shape

def tile_images(img_nhwc):
    img_nhwc = np.asarray(img_nhwc)
    (N, h, w, c) = img_nhwc.shape
    H = int(np.ceil(np.sqrt(N)))
    W = int(np.ceil(float(N) / H))
    img_nhwc = np.array(list(img_nhwc) + [img_nhwc[0] * 0 for _ in range(N, H * W)])
    img_HWhwc = img_nhwc.reshape(H, W, h, w, c)
    img_HhWwc = img_HWhwc.transpose(0, 2, 1, 3, 4)
    img_Hh_Ww_c = img_HhWwc.reshape(H * h, W * w, c)
    return img_Hh_Ww_c
