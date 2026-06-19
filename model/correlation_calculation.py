# -*- coding: utf-8 -*-

import torch
import time

def CorrelationMatrix(G, b, tau=0, tol=1.0e-6):
    # Initialize parameters and make G symmetric
    n, m = G.shape
    G = (G + G.T) / 2  # Ensure G is symmetric

    b0 = torch.ones((n,1), dtype = torch.float32, device=G.device)  # Default value for b0
    c = torch.ones((n,1), dtype = torch.float32, device=G.device)   # Diagonal preconditioner
    error_tol = 1.0e-6  # Default termination accuracy
    
    b0 = b
    b0 =  b0 - tau*torch.ones((n,1), dtype = torch.float32, device=G.device)
    G  =  G - tau*torch.eye(n, dtype = torch.float32, device=G.device)
    error_tol = max(1.0e-12,tol);
    
    Res_b = torch.zeros((300,1), dtype = torch.float32, device=G.device)
    
    max_iter = 500
    iter_inner = 20
    max_pcgs = 200
    sigma_1 = 1.0e-4  # Line search tolerance
    norm_b0 = torch.norm(b0)
    tol = 1.0e-2
    
    # Set initial values
    y = torch.zeros((n,1), dtype = torch.float32, device=G.device)  # Initial point
    k = 0
    f_eval = 0
    time_used = 0
    
    # Objective value calculation
    val_G = torch.sum(G * G) / 2
    X = G + torch.diag(y)

    # Eigenvalue decomposition for the initial X
    eig_time_start = time.time()
    P, lambda_vals = Mymexeig(X)
    eig_time = time.time() - eig_time_start
    
    f0, Fy = gradient(y, lambda_vals, P, b0, n)
    Initial_f = val_G - f0

    X = PCA(X, lambda_vals, P, b0, n)  # Generate a feasible primal solution using PCA
    val_obj = torch.sum((X - G) ** 2) / 2
    gap = (val_obj - Initial_f) / (1 + abs(Initial_f) + abs(val_obj))

    f = f0
    f_eval += 1
    b = b0 - Fy
    norm_b = torch.norm(b)
    time_used = time.time() - time_used
    eta = norm_b / (1 + norm_b0)
    Omega12 = omega_mat(P, lambda_vals, n)
    x0 = y

    # Iteration loop
    while eta > error_tol and k < max_iter:
        size_plus = Omega12.size(0)  # Check if there are positive eigenvalues
        if size_plus > 0:
            c = precond_matrix(Omega12, P, n)  # Preconditioner
        
        if size_plus > 0:
            pcg_time_start = time.time()
            d, flag, relres, iterk = pre_cg(b, tol, max_pcgs, c, Omega12, P, n)
            pcg_time = time.time() - pcg_time_start
        else:
            d = b0 - Fy

        slope = (Fy - b0).T @ d  # nabla f d

        y = x0 + d  # Temporary update

        X = G + torch.diag(y.squeeze())

        eig_time_start = time.time()
        P, lambda_vals = Mymexeig(X)
        eig_time += time.time() - eig_time_start
        f, Fy = gradient(y, lambda_vals, P, b0, n)

        k_inner = 0
        while k_inner <= iter_inner and f > f0 + sigma_1 * 0.5**k_inner * slope + 1.0e-6:
            k_inner += 1
            y = x0 + 0.5**k_inner * d  # Backtracking

            X = G + torch.diag(y.squeeze())

            eig_time_start = time.time()
            P, lambda_vals = Mymexeig(X)
            eig_time += time.time() - eig_time_start
            f, Fy = gradient(y, lambda_vals, P, b0, n)

        f_eval += k_inner + 1
        x0 = y
        f0 = f
        val_dual = val_G - f0
        X = PCA(X, lambda_vals, P, b0, n)
        val_obj = torch.sum((X - G) ** 2) / 2
        gap = (val_obj - val_dual) / (1 + abs(val_dual) + abs(val_obj))

        k += 1
        b = b0 - Fy
        norm_b = torch.norm(b)
        eta = norm_b / (1 + norm_b0)
        time_used = time.time() - time_used
        Omega12 = omega_mat(P, lambda_vals, n)

    rank_X = (lambda_vals > 0).sum().item()
    Final_f = val_G - f
    if tau > 0:
        X = X + tau * torch.eye(n, dtype = torch.float32, device=G.device)
    
    time_used = time.time() - time_used
    return X, y


def gradient(y, lambda_vals, P, b0, n):
    """
    PyTorch 实现的 gradient 函数。
    输入:
        y: 当前变量向量
        lambda_vals: 特征值向量
        P: 特征向量矩阵
        b0: 初始向量
        n: 矩阵维度
    输出:
        f: 目标函数值
        Fy: 梯度向量
    """
    # 计算正特征值的个数
    rankX = (lambda_vals > 0).sum().item()

    if rankX == 0:
        Fy = torch.zeros((n,1), dtype=torch.float32, device=y.device)
        f = 0.0
    else:
        if rankX < n:
            P1 = P[:, :rankX]
            lambdanew = lambda_vals[:rankX]
        else:
            P1 = P
            lambdanew = lambda_vals

        # 计算 sqrt(lambdanew)
        lambdanew_sqrt = torch.diag(lambdanew.sqrt().squeeze())

        # 计算 Ptmp = P1 * diag(sqrt(lambdanew))
        Ptmp = P1 @ lambdanew_sqrt

        # 计算 Fy = sum(Ptmp .* Ptmp, dim=2)
        Fy = (Ptmp * Ptmp).sum(dim=1).view(-1,1)

        # 计算 f = ||lambdanew||^2
        f = lambdanew.pow(2).sum().item()

    # 最终计算目标函数值
    f = 0.5 * f - (b0.T @ y)
    return f.squeeze(), Fy

def PCA(X, lambda_vals, P, b0, n):
    Ip = lambda_vals > 0
    r = Ip.sum().item()

    if r == 0:
        X = torch.zeros((n, n), dtype=torch.float32, device=X.device)
    elif r == n:
        pass  # No change needed
    elif r <= n // 2:
        lambda1 = lambda_vals[Ip] ** 0.5
        P1 = P[:, :r]
        if r > 1:
            P1 = P1 @ torch.diag(lambda1)
            X = P1 @ P1.t()
        else:
            X = lambda1.item() ** 2 * P1 @ P1.t()
    else:
        lambda2 = -lambda_vals[r:]
        lambda2 = lambda2 ** 0.5
        P2 = P[:, r:]
        P2 = P2 @ torch.diag(lambda2.squeeze())
        X = X + P2 @ P2.t()

    # Make X positive semidefinite with diagonal elements exactly b0
    d = torch.diagonal(X).unsqueeze(1)
    d = torch.maximum(d, b0)
    for i in range(n):
        X[i, i] = d[i]
    
    d = d.pow(-0.5)
    d = d * b0.pow(0.5)
    D = torch.diag(d.squeeze())
    X = D @ X @ D

    return X

def omega_mat(P, lambda_, n):
    # We compute omega only for 1 <= |idx| <= n - 1
    idx_idp = lambda_ > 0
    idx_idm = ~idx_idp
    r = idx_idp.sum().item()
    
    if r > 0:
        if r == n:
            Omega12 = torch.ones((n, n), dtype=torch.float32, device=P.device)
        else:
            s = n - r
            dp = lambda_[:r]
            dn = lambda_[r:]
            Omega12 = (dp * torch.ones((1, s), dtype=torch.float32, device=P.device)) / (
                dp.abs() * torch.ones((1, s), dtype=torch.float32, device=P.device) + 
                torch.ones(r, 1, dtype=torch.float32, device=P.device) * dn.T.abs())
    else:
        Omega12 = None
    
    # Perturbation (Placeholder for additional functionality if needed)
    
    return Omega12

def Jacobian_matrix(x, Omega12, P, n):
    Ax = torch.zeros((n,1), dtype=torch.float32, device=x.device)
    r, s = Omega12.shape
    #print(x.shape)
    if r > 0 and r < n:
        P1 = P[:, :r]
        P2 = P[:, r:]
        O12 = Omega12 * (P1.t() @ (P2 * x))
        PO = (P1 @ O12) * P2
        om = torch.ones((n,1), dtype=torch.float32, device=x.device)
        hh = 2 * PO @ om[:s]  # hh = 2 * diag(P1 * (Omega12 * (P1' * H * P2)) * P2')
        
        if r < n / 2:
            PP1 = P1 @ P1.t()
            PP11 = PP1 ** 2
            Ax = PP11 @ x + hh + 1e-10 * x  # Ax = P1 * P1' * H * P1 * P1' + hh + 1e-10 * x
        else:
            PP2 = P2 @ P2.t()
            PP22 = PP2 ** 2
            Ax = x + PP22 @ x + hh - 2 * x * (torch.diag(PP2).view(-1,1)) + 1e-10 * x  # Use the property P1*P1' + P2*P2' = E
    else:
        if r == n:
            Ax = (1 + 1.0e-10) * x
    
    return Ax

def pre_cg(b, tol, max_pcgs, c, Omega12, P, n):
    # Initializations
    r = b.clone()  # Initial guess x0 = 0, so r = b
    n2b = torch.norm(b)  # Norm of b
    tolb = tol * n2b  # Relative tolerance
    p1 = torch.zeros((n,1), dtype=torch.float32, device=b.device)
    flag = 1
    iterk = 0
    relres = 1000  # To give a big value on relres
    
    # Precondition
    z = r / c  # z = M \ r; M = diag(c) if M is not identity
    rz1 = r.T @ z
    rz2 = 1
    d = z
    
    # CG iteration
    for k in range(1, max_pcgs + 1):
        if k > 1:
            beta = rz1 / rz2
            d = z + beta * d
        
        # w = Jacobian_matrix(d, Omega12, P, n); # w = A(d)
        w = Jacobian_matrix(d, Omega12, P, n)  # W = A(d)
        # print(d.shape)
        # print(w.shape)
        denom = d.T @ w
        iterk = k
        relres = torch.norm(r) / n2b  # Relative residue = norm(r) / norm(b)
        
        if denom <= 0:
            sssss = 0  # Placeholder variable
            p1 = d / torch.norm(d)  # d is not a descent direction
            break  # Exit the loop
        else:
            alpha = rz1 / denom
            p1 = p1 + alpha * d
            r = r - alpha * w
        
        z = r / c  # z = M \ r; M = diag(c) if M is not identity
        
        if torch.norm(r) <= tolb:  # Exit if Hp = b solved within the relative tolerance
            iterk = k
            relres = torch.norm(r) / n2b  # Relative residue = norm(r) / norm(b)
            flag = 0
            break
        
        rz2 = rz1
        rz1 = r.T @ z
    
    return p1, flag, relres, iterk

def precond_matrix(Omega12, P, n):
    r, s = Omega12.shape
    c = torch.ones((n,1), dtype=torch.float32, device=Omega12.device)

    if r > 0:
        if r < n / 2:
            H = P.t()
            H = H * H  # Element-wise square of P'

            H12 = H[:r, :].t() @ Omega12
            d = torch.ones((n,1), dtype=torch.float32, device=Omega12.device)

            for i in range(n):
                c[i] = torch.sum(H[:r, i]) * (d.t() @ H[:r, i])
                c[i] = c[i] + 2.0 * (H12[i, :] @ H[r:n, i])
                if c[i] < 1.0e-8:
                    c[i] = 1.0e-8
        else:  # If r >= n/2, use a complementary formula
            if r < n:
                H = P.t()
                H = H * H  # Element-wise square of P'

                Omega12 = torch.ones((r, s), dtype=torch.float32, device=Omega12.device) - Omega12
                H12 = Omega12 @ H[r:n, :]
                d = torch.ones((s,1), dtype=torch.float32, device=Omega12.device)
                dd = torch.ones((n,1), dtype=torch.float32, device=Omega12.device)

                for i in range(n):
                    c[i] = torch.sum(H[r:n, i]) * (d.t() @ H[r:n, i])
                    c[i] = c[i] + 2.0 * (H[:r, i].t() @ H12[:, i])
                    alpha = torch.sum(H[:, i])
                    c[i] = alpha * (H[:, i].t() @ dd) - c[i]
                    if c[i] < 1.0e-8:
                        c[i] = 1.0e-8

    return c

def Mymexeig(X):
    # Check if custom mexeig is available (simulated here as we do not have mexeig in PyTorch)
    # Since mexeig is a custom MATLAB function, we cannot directly replicate it.
    # Here, we just use PyTorch's own eigenvalue solver.
    
    # Ensure that X is a tensor
    X = X.to(torch.float32)  # Ensure the matrix is of type float64 for stability

    # Compute eigenvalues and eigenvectors using PyTorch's eig function
    eigenvalues, eigenvectors = torch.linalg.eigh(X)

    # Since we are working with real-valued matrices, we discard the imaginary parts
    eigenvalues = eigenvalues.real
    eigenvectors = eigenvectors.real

    # Sort eigenvalues in descending order and reorder eigenvectors accordingly
    sorted_indices = torch.argsort(eigenvalues, descending=True)
    lambda_sorted = eigenvalues[sorted_indices]
    P_sorted = eigenvectors[:, sorted_indices]

    return P_sorted, lambda_sorted.view(-1,1)


def correlation(dis_t, fault_type):
    
    device = dis_t.device
    sta_num = dis_t.shape[0]
    
    if fault_type == 'strike_slip':
        corr_energy = torch.exp(-(dis_t/13.15)**0.614)
        corr_miut = torch.exp(-(dis_t/6.042)**0.449)
        corr_sigmat = torch.exp(-(dis_t/2.161)**0.251)
    
        cor_miuf_intra = torch.exp(-(dis_t/17.66)**0.693)
        cor_sigmaf_intra = torch.exp(-(dis_t/3.569)**0.344)
        cross_cor_intra = -0.581 * torch.eye(sta_num, dtype=torch.float32).to(device)
        joint_cor_intra = torch.cat((torch.cat((cor_miuf_intra, cross_cor_intra),dim=1), torch.cat((cross_cor_intra, cor_sigmaf_intra),dim=1)), dim=0)
    
    else:
        corr_energy = torch.exp(-(dis_t/10.89)**0.605)
        corr_miut = torch.exp(-(dis_t/7.963)**0.606)
        corr_sigmat = torch.exp(-(dis_t/10.00)**0.410)
    
        cor_miuf_intra = torch.exp(-(dis_t/12.56)**0.587)
        cor_sigmaf_intra = torch.exp(-(dis_t/9.591)**0.584)
        cross_cor_intra = -0.602 * torch.eye(sta_num, dtype=torch.float32).to(device)
        joint_cor_intra = torch.cat((torch.cat((cor_miuf_intra, cross_cor_intra),dim=1), torch.cat((cross_cor_intra, cor_sigmaf_intra),dim=1)), dim=0)
    
    tau=1.0e-5
    tol=0.000023
    b_joint = torch.ones((2*sta_num,1), dtype = torch.float32, device=joint_cor_intra.device)
    b_energy = torch.ones((sta_num,1), dtype = torch.float32, device=joint_cor_intra.device)
    b_miut = torch.ones((sta_num,1), dtype = torch.float32, device=joint_cor_intra.device)
    b_sigmat = torch.ones((sta_num,1), dtype = torch.float32, device=joint_cor_intra.device)
    
    joint_cor_intra, _ = CorrelationMatrix(joint_cor_intra, b_joint, tau, tol)
    corr_energy, _ = CorrelationMatrix(corr_energy, b_energy, tau, tol)
    corr_miut, _ = CorrelationMatrix(corr_miut, b_miut, tau, tol)
    corr_sigmat, _ = CorrelationMatrix(corr_sigmat, b_sigmat, tau, tol)
    
    return corr_energy, corr_miut, corr_sigmat, joint_cor_intra