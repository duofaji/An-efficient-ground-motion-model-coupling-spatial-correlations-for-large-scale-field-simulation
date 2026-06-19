# -*- coding: utf-8 -*-
import torch
import numpy as np
from correlation_calculation import correlation
from covariance_calculation import covariance
from torch.distributions import MultivariateNormal


def residual(dis_sta, fault_type, args):
    with torch.no_grad():
        corr_energy, corr_miut, corr_sigmat, joint_cor_intra = correlation(dis_sta, fault_type)
        cov_energy, cov_miut, cov_sigmat, joint_cov_intra, joint_cov_inter = covariance(corr_energy, corr_miut, corr_sigmat, joint_cor_intra, fault_type)
        
        torch.manual_seed(args.seed)
        
        sta_num = dis_sta.shape[0]
        
        mean = torch.zeros((sta_num,), dtype=torch.float32, device=dis_sta.device)
        joint_distribution_energy = MultivariateNormal(mean, cov_energy)
        r_energy = joint_distribution_energy.sample().to(dis_sta.device)
    
        joint_distribution_miut = MultivariateNormal(mean, cov_miut)
        r_miut = joint_distribution_miut.sample().to(dis_sta.device)
    
        joint_distribution_sigmat = MultivariateNormal(mean, cov_sigmat)
        r_sigmat = joint_distribution_sigmat.sample().to(dis_sta.device)
    
        mean = torch.zeros((sta_num*2,),dtype = torch.float32, device=dis_sta.device)
        joint_distribution_all_intra = MultivariateNormal(mean, joint_cov_intra)
        r_all_intra= joint_distribution_all_intra.sample().to(dis_sta.device)
        r_miuf_intra = r_all_intra[:sta_num]
        r_sigmaf_intra = r_all_intra[sta_num:]
    
        mean = torch.zeros((2,),dtype = torch.float32, device=dis_sta.device)
        joint_distribution_all_inter = MultivariateNormal(mean, joint_cov_inter)
        r_all_inter= joint_distribution_all_inter.sample((sta_num,)).to(dis_sta.device)
        r_miuf_inter = r_all_inter[:,0]
        r_sigmaf_inter = r_all_inter[:,1]
    
        r_miuf = r_miuf_intra + r_miuf_inter
        r_sigmaf = r_sigmaf_intra + r_sigmaf_inter
        
        r_coeffs = {'r_energy': r_energy,
                    'r_miut': r_miut,
                    'r_sigmat': r_sigmat,
                    'r_miuf': r_miuf,
                    'r_sigmaf': r_sigmaf}
    
    return r_coeffs

