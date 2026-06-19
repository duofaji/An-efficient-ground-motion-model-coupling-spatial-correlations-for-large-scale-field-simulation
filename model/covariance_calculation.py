# -*- coding: utf-8 -*-

import numpy as np
import torch


def covariance(corr_energy, corr_miut, corr_sigmat, joint_cor_intra, fault_type):
    sta_num = corr_energy.shape[0]
    
    if fault_type == 'strike_slip':
        cov_energy = corr_energy*0.100489 + 0.0256
        cov_miut = corr_miut*0.700569 + 0.146689
        cov_sigmat = corr_sigmat*0.214369 + 0.049284
        
        joint_cov_intra = joint_cor_intra.clone()
        joint_cov_intra[:sta_num,:sta_num] = 0.492804*joint_cor_intra[:sta_num,:sta_num]
        joint_cov_intra[:sta_num,sta_num:] = 0.629694*joint_cor_intra[:sta_num,sta_num:]
        joint_cov_intra[sta_num:,:sta_num] = 0.629694*joint_cor_intra[sta_num:,:sta_num]
        joint_cov_intra[sta_num:,sta_num:] = 0.804609*joint_cor_intra[sta_num:,sta_num:]
        
        joint_cov_inter = torch.ones((2,2), dtype=torch.float32, device=corr_energy.device)
        joint_cov_inter[0,0] = 0.136161
        joint_cov_inter[0,1] = 0.112914*-0.581
        joint_cov_inter[1,0] = 0.112914*-0.581
        joint_cov_inter[1,1] = 0.093636
        
    else:
        cov_energy = corr_energy*0.175561 + 0.01692601
        cov_miut = corr_miut*0.72165025 + 0.09144576
        cov_sigmat = corr_sigmat*0.19149376 + 0.06135529
        
        joint_cov_intra = joint_cor_intra.clone()
        joint_cov_intra[:sta_num,:sta_num] = 0.51494976*joint_cor_intra[:sta_num,:sta_num]
        joint_cov_intra[:sta_num,sta_num:] = 0.68502096*joint_cor_intra[:sta_num,sta_num:]
        joint_cov_intra[sta_num:,:sta_num] = 0.68502096*joint_cor_intra[sta_num:,:sta_num]
        joint_cov_intra[sta_num:,sta_num:] = 0.91126116*joint_cor_intra[sta_num:,sta_num:]
        
        joint_cov_inter = torch.ones((2,2), dtype=torch.float32, device=corr_energy.device)
        joint_cov_inter[0,0] = 0.19545241
        joint_cov_inter[0,1] = 0.06529817*-0.602
        joint_cov_inter[1,0] = 0.06529817*-0.602
        joint_cov_inter[1,1] = 0.02181529
    
    return cov_energy, cov_miut, cov_sigmat, joint_cov_intra, joint_cov_inter
