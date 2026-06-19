# -*- coding: utf-8 -*-
import torch
import h5py
from tqdm import tqdm
import numpy as np

def lognormal_function(x, mu, sig, f_shape):
    mu = mu.view(-1,1).transpose(1,0).repeat(f_shape,1)
    sig = sig.view(-1,1).transpose(1,0).repeat(f_shape,1)
    out = (1/((2*torch.pi)**0.5*(x*sig)))*torch.exp(-((torch.log(x)-mu)**2)/(2*sig**2))
    return out

def lognorm_function(x, a, b, t_shape):
    a = a.view(-1,1).repeat(1,t_shape)
    b = b.view(-1,1).repeat(1,t_shape)
    x = x/b
    out = (1/(x*(2*torch.pi)**0.5*a))*torch.exp(-((torch.log(x))**2)/(2*a**2))/b
    
    return out

def srm_cal(output_file, energy, miu_f, sigma_f, miu_t, sigma_t, f_min, f_max, dt, duration):
    file = h5py.File(output_file, "w")
    device = energy.device
    sta_num = energy.shape[0]
    
    f = np.arange(f_min,f_max,0.01)
    f_shape = f.shape[0]
    f = np.reshape(f,(f_shape,1))
    f = torch.tensor(f, dtype = torch.float32).to(device)

    t = np.arange(0.01,duration,dt)
    t_shape = t.shape[0]
    t = np.reshape(t,(1,t_shape))
    t = torch.tensor(t, dtype = torch.float32).to(device)
    
    for k in tqdm(range(sta_num)):
        
        torch.manual_seed(k)
        
        fai = 2*torch.pi*torch.rand((f_shape,1))
        fai = torch.tile(fai,(1,t_shape)).to(device)
    
        s_f = lognormal_function(f, miu_f[k], sigma_f[k], f_shape)
        s_t = lognorm_function(t, miu_t[k], sigma_t[k], t_shape)
        torch.manual_seed(k)
        shuffled_indices = torch.randperm(f_shape)
        fai = fai[shuffled_indices]
        wave_pre = (0.02*energy[k])**0.5*torch.sum(s_f**0.5*torch.cos(2*torch.pi*torch.mm(f,t)+fai),axis=0)*s_t**0.5
        
        wave_pre = wave_pre.cpu().numpy()
        d = file.create_dataset(str(k), data=wave_pre)
    
    file.close()
