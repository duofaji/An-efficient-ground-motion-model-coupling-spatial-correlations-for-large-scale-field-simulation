# -*- coding: utf-8 -*-
import torch
import numpy as np
from scipy.stats import norm
from scipy.stats import loggamma
from scipy.stats import johnsonsb
from scipy.stats import johnsonsu
from scipy.stats import beta
from scipy.stats import gengamma
from scipy.stats import gennorm
from scipy.stats import genhyperbolic
from scipy.stats import exponweib


def func_e(c,M,R,V):
    #Magnitude term
    out_M = c[0] + c[1]*M + c[2]*M**2
    
    #Path term
    out_R = (c[3] + c[4])*torch.log((R**2+c[5]**2)**0.5)
    
    #Site term
    out_S = c[6]*torch.log(V/760)
            
    out = out_M + out_R + out_S
    
    return out


def func_f(c,M,R,V):
    out = c[0] + c[1]*M + c[2]*R + c[3]*torch.log(V/760)
    return out


def func_t(c,M,R,V):
    out = c[0] + c[1]*M + (c[2]+c[3]*M)*torch.log((R**2+c[4]**2)**0.5) + c[5]*torch.log(V/760)
    return out


def tf_equation(fault_type, m, R, V, coeffs, r_coeffs):
    if fault_type == 'strike_slip':
        energy_1 = func_e(coeffs['energy'], m, R, V) + r_coeffs['r_energy']
        energy_1 = energy_1.cpu().numpy()
    
        c = 2.1959580276023987
    
        energy_2 = norm.cdf(energy_1)
        energy = loggamma.ppf(energy_2, c, loc=-10.680357669773588, scale = 4.452882412425727)
        energy = np.exp(energy)
    
        miu_f_1 = func_f(coeffs['miuf'], m, R, V) + r_coeffs['r_miuf']
        miu_f_1 = miu_f_1.cpu().numpy()
    
        c = 1.032082364756353
        d = 3.5745162083350728
    
        miu_f_2 = norm.cdf(miu_f_1)
        miu_f = johnsonsb.ppf(miu_f_2, c,d, loc=-3.2783613357915273, scale = 9.73621699644454)
    
        sigma_f_1 = func_f(coeffs['sigmaf'], m, R, V) + r_coeffs['r_sigmaf']
        sigma_f_1 = sigma_f_1.cpu().numpy()
    
        a = -1.2605879868246053
        b = 3.534750927741496
    
        sigma_f_2 = norm.cdf(sigma_f_1)
        sigma_f = johnsonsu.ppf(sigma_f_2, a, b, loc=0.4591172423580426, scale =0.53740800235289925)
    
        miu_t_1 = func_t(coeffs['miut'], m, R, V) + r_coeffs['r_miut']
        miu_t_1 = miu_t_1.cpu().numpy()
    
        a = -2.379408298241054
        b = 2.384488334698428
    
        miu_t_2 = norm.cdf(miu_t_1)
        miu_t = johnsonsu.ppf(miu_t_2, a, b, loc=0.17175139405855497, scale =0.21693926294341576)
    
        sigma_t_1 = func_t(coeffs['sigmat'], m, R, V) + r_coeffs['r_sigmat']
        sigma_t_1 = sigma_t_1.cpu().numpy()
    
        c = 2.1546905127548013
        d = 7.077312011972015
    
        sigma_t_2 = norm.cdf(sigma_t_1)
        sigma_t = beta.ppf(sigma_t_2, c, d, loc=0.7510499007274951, scale = 90.48675342348389)
        
    else:
        energy_1 = func_e(coeffs['energy'], m, R, V) + r_coeffs['r_energy']
        energy_1 = energy_1.cpu().numpy()

        a = 0.2785186358273507
        b = 10.092888171878535
        
        energy_2 = norm.cdf(energy_1)
        energy = gengamma.ppf(energy_2, a, b, loc=-15.406272363428686, scale = 12.555365802140317)
        energy = np.exp(energy)

        miu_f_1 = func_f(coeffs['miuf'], m, R, V) + r_coeffs['r_miuf']
        miu_f_1 = miu_f_1.cpu().numpy()
        
        c = 2.9265900815466406
        
        miu_f_2 = norm.cdf(miu_f_1)
        miu_f = gennorm.ppf(miu_f_2, c, loc=0.7252185176753572, scale = 1.1991239418860382)
        
        sigma_f_1 = func_f(coeffs['sigmaf'], m, R, V) + r_coeffs['r_sigmaf']
        sigma_f_1 = sigma_f_1.cpu().numpy()
        
        c = -0.9511529496268702
        d = 3.1986796114479312
        
        sigma_f_2 = norm.cdf(sigma_f_1)
        sigma_f = johnsonsu.ppf(sigma_f_2, c, d, loc=0.521601481219685, scale = 0.5045025111794772)
        
        miu_t_1 = func_t(coeffs['miut'], m, R, V) + r_coeffs['r_miut']
        miu_t_1 = miu_t_1.cpu().numpy()
        
        p = 0.6334046569086264
        a = 4.245315747303589
        b = 2.8768613621768795
        
        miu_t_2 = norm.cdf(miu_t_1)
        miu_t = genhyperbolic.ppf(miu_t_2, p, a, b, loc=0.2662794140757291, scale =0.17140270033564703)
        
        sigma_t_1 = func_t(coeffs['sigmat'], m, R, V) + r_coeffs['r_sigmat']
        sigma_t_1 = sigma_t_1.cpu().numpy()
        
        a = 1.0416500933541135
        b = 1.4793411611109637
        
        sigma_t_2 = norm.cdf(sigma_t_1)
        sigma_t = exponweib.ppf(sigma_t_2, a, b, loc=0.8919394358956715, scale =20.871430492646162)

    return energy, miu_f, sigma_f, miu_t, sigma_t