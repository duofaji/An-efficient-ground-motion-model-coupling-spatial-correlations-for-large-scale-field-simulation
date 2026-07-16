# -*- coding: utf-8 -*-
import time
from typing import Dict, Optional, Tuple

import torch


def _symmetrize(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.transpose(-1, -2))


def _normalize_to_diagonal(
    matrix: torch.Tensor,
    diagonal_target: torch.Tensor,
) -> torch.Tensor:
    matrix = _symmetrize(matrix)
    target = diagonal_target.reshape(-1).to(dtype=matrix.dtype, device=matrix.device)

    tiny = torch.finfo(matrix.dtype).tiny
    current_diag = torch.diagonal(matrix).clamp_min(tiny)
    scale = torch.sqrt(target / current_diag)
    matrix = scale[:, None] * matrix * scale[None, :]
    matrix = _symmetrize(matrix)

    matrix.diagonal().copy_(target)
    return _symmetrize(matrix)


@torch.no_grad()
def check_positive_definite(
    matrix: torch.Tensor,
    name: str = "matrix",
    symmetry_tol: Optional[float] = None,
    psd_tol: Optional[float] = None,
    pd_tol: float = 0.0,
    verbose: bool = True,
) -> Dict[str, object]:
    
    if not isinstance(matrix, torch.Tensor):
        matrix = torch.as_tensor(matrix)

    n = matrix.shape[0]
    original_dtype = matrix.dtype
    if not matrix.is_floating_point():
        matrix = matrix.to(torch.float64)

    finite = bool(torch.isfinite(matrix).all().item())
    if not finite:
        result = {
            "name": name,
            "shape": tuple(matrix.shape),
            "dtype": str(original_dtype),
            "all_finite": False,
            "is_symmetric": False,
            "is_positive_semidefinite": False,
            "is_positive_definite": False,
            "cholesky_success": False,
            "min_eigenvalue": float("nan"),
            "max_eigenvalue": float("nan"),
            "condition_number": float("inf"),
            "symmetry_error": float("nan"),
            "max_diagonal_error_from_one": float("nan"),
        }
        return result

    work = matrix.detach().to(torch.float64)
    symmetry_error = float(torch.max(torch.abs(work - work.T)).item())
    work_sym = _symmetrize(work)

    eps = torch.finfo(torch.float64).eps
    matrix_scale = max(float(torch.max(torch.abs(work_sym)).item()), 1.0)
    if symmetry_tol is None:
        symmetry_tol = 100.0 * eps * n * matrix_scale
    if psd_tol is None:
        psd_tol = 100.0 * eps * n * matrix_scale

    eigenvalues = torch.linalg.eigvalsh(work_sym)
    min_eig = float(eigenvalues[0].item())
    max_eig = float(eigenvalues[-1].item())

    is_symmetric = symmetry_error <= symmetry_tol
    is_psd = is_symmetric and min_eig >= -float(psd_tol)
    is_pd = is_symmetric and min_eig > float(pd_tol)

    chol_matrix = work_sym - float(pd_tol) * torch.eye(
        n, dtype=work_sym.dtype, device=work_sym.device
    )
    _, chol_info = torch.linalg.cholesky_ex(chol_matrix, check_errors=False)
    cholesky_success = bool((chol_info == 0).item())

    if min_eig > 0:
        condition_number = max_eig / min_eig
    else:
        condition_number = float("inf")

    diag = torch.diagonal(work_sym)
    max_diag_error = float(torch.max(torch.abs(diag - 1.0)).item())

    result = {
        "name": name,
        "shape": tuple(matrix.shape),
        "dtype": str(original_dtype),
        "all_finite": True,
        "is_symmetric": is_symmetric,
        "is_positive_semidefinite": is_psd,
        "is_positive_definite": is_pd and cholesky_success,
        "cholesky_success": cholesky_success,
        "min_eigenvalue": min_eig,
        "max_eigenvalue": max_eig,
        "condition_number": condition_number,
        "symmetry_error": symmetry_error,
        "max_diagonal_error_from_one": max_diag_error,
        "symmetry_tol": float(symmetry_tol),
        "psd_tol": float(psd_tol),
        "pd_tol": float(pd_tol),
    }

    if verbose:
        print(
            f"[{name}] shape={tuple(matrix.shape)}, dtype={original_dtype}, "
            f"symmetric={is_symmetric}, PSD={is_psd}, "
            f"PD={result['is_positive_definite']}, chol={cholesky_success}"
        )
        print(
            f"[{name}] min_eig={min_eig:.6e}, max_eig={max_eig:.6e}, "
            f"cond={condition_number:.6e}, symmetry_error={symmetry_error:.6e}, "
            f"diag_error={max_diag_error:.6e}"
        )

    return result


@torch.no_grad()
def is_positive_definite(
    matrix: torch.Tensor,
    pd_tol: float = 0.0,
) -> bool:
    return bool(
        check_positive_definite(
            matrix,
            pd_tol=pd_tol,
            verbose=False,
        )["is_positive_definite"]
    )


@torch.no_grad()
def enforce_positive_definite_correlation(
    matrix: torch.Tensor,
    diagonal_target: Optional[torch.Tensor] = None,
    min_eigenvalue: Optional[float] = None,
    output_dtype: Optional[torch.dtype] = None,
    max_tries: int = 10,
) -> Tuple[torch.Tensor, float]:

    n = matrix.shape[0]
    device = matrix.device
    if output_dtype is None:
        output_dtype = matrix.dtype

    work = matrix.to(torch.float64)
    if diagonal_target is None:
        diagonal_target = torch.ones(n, dtype=torch.float64, device=device)
    else:
        diagonal_target = diagonal_target.reshape(-1).to(torch.float64).to(device)

    work = _normalize_to_diagonal(work, diagonal_target)

    if min_eigenvalue is None:
        if output_dtype in (torch.float16, torch.bfloat16, torch.float32):
            dtype_eps = torch.finfo(output_dtype).eps
            min_eigenvalue = max(1.0e-6, 10.0 * n * dtype_eps)
        else:
            min_eigenvalue = 1.0e-10

    floor = float(min_eigenvalue)
    eye = torch.eye(n, dtype=work.dtype, device=device)

    for _ in range(max_tries):
        work = _symmetrize(work)
        eigvals = torch.linalg.eigvalsh(work)
        current_min = float(eigvals[0].item())

        if current_min < floor:
            work = work + (floor - current_min) * eye

        work = _normalize_to_diagonal(work, diagonal_target)
        candidate = work.to(output_dtype)
        candidate = _symmetrize(candidate)
        candidate.diagonal().copy_(diagonal_target.to(output_dtype))
        candidate = _symmetrize(candidate)

        _, info = torch.linalg.cholesky_ex(candidate, check_errors=False)
        if bool((info == 0).item()):
            return candidate, floor

        floor *= 10.0

    diagnostic = check_positive_definite(candidate, verbose=False)
    raise RuntimeError(
        f"min_eig={diagnostic['min_eigenvalue']:.6e}, "
        f"dtype={output_dtype}, n={n}, last_floor={floor:.6e}。"
    )


def CorrelationMatrix(
    G: torch.Tensor,
    b: torch.Tensor,
    tau: float = 0.0,
    tol: float = 1.0e-6,
    enforce_pd: bool = True,
    pd_eps: Optional[float] = None,
    return_dtype: Optional[torch.dtype] = None,
):
    input_dtype = G.dtype
    if return_dtype is None:
        return_dtype = input_dtype

    work_dtype = torch.float64
    G = G.to(work_dtype)
    b_target = b.reshape(-1, 1).to(dtype=work_dtype, device=G.device)

    n = G.shape[0]
    G = _symmetrize(G)

    b0 = b_target - tau * torch.ones((n, 1), dtype=work_dtype, device=G.device)

    G = G - tau * torch.eye(n, dtype=work_dtype, device=G.device)
    error_tol = max(1.0e-12, float(tol))

    max_iter = 500
    iter_inner = 20
    max_pcgs = 200
    sigma_1 = 1.0e-4
    norm_b0 = torch.norm(b0)
    pcg_tol = 1.0e-2

    y = torch.zeros((n, 1), dtype=work_dtype, device=G.device)
    k = 0

    val_G = torch.sum(G * G) / 2

    X = G + torch.diag(y.reshape(-1))

    P, lambda_vals = Mymexeig(X)
    f0, Fy = gradient(y, lambda_vals, P, b0, n)
    initial_f = val_G - f0

    X = PCA(X, lambda_vals, P, b0, n)
    val_obj = torch.sum((X - G) ** 2) / 2
    _ = (val_obj - initial_f) / (1 + abs(initial_f) + abs(val_obj))

    f = f0
    b_residual = b0 - Fy
    norm_b = torch.norm(b_residual)
    eta = norm_b / (1 + norm_b0)
    Omega12 = omega_mat(P, lambda_vals, n)
    x0 = y.clone()

    while eta > error_tol and k < max_iter:
        size_plus = Omega12.size(0)

        if size_plus > 0:
            c = precond_matrix(Omega12, P, n)
            d, _, _, _ = pre_cg(
                b_residual, pcg_tol, max_pcgs, c, Omega12, P, n
            )
        else:
            d = b0 - Fy

        slope = ((Fy - b0).T @ d).squeeze()
        y = x0 + d
        X = G + torch.diag(y.reshape(-1))

        P, lambda_vals = Mymexeig(X)
        f, Fy = gradient(y, lambda_vals, P, b0, n)

        k_inner = 0
        while (
            k_inner <= iter_inner
            and bool((f > f0 + sigma_1 * (0.5**k_inner) * slope + 1.0e-12).item())
        ):
            k_inner += 1
            y = x0 + (0.5**k_inner) * d
            X = G + torch.diag(y.reshape(-1))
            P, lambda_vals = Mymexeig(X)
            f, Fy = gradient(y, lambda_vals, P, b0, n)

        x0 = y.clone()
        f0 = f
        X = PCA(X, lambda_vals, P, b0, n)

        k += 1
        b_residual = b0 - Fy
        norm_b = torch.norm(b_residual)
        eta = norm_b / (1 + norm_b0)
        Omega12 = omega_mat(P, lambda_vals, n)

    if tau > 0:
        X = X + tau * torch.eye(n, dtype=work_dtype, device=G.device)

    X = _normalize_to_diagonal(X, b_target)

    if enforce_pd:
        X, _ = enforce_positive_definite_correlation(
            X,
            diagonal_target=b_target,
            min_eigenvalue=pd_eps,
            output_dtype=return_dtype,
        )
    else:
        X = X.to(return_dtype)
        X = _symmetrize(X)

    return X, y.to(return_dtype)


def gradient(y, lambda_vals, P, b0, n):
    rankX = int((lambda_vals > 0).sum().item())

    if rankX == 0:
        Fy = torch.zeros((n, 1), dtype=y.dtype, device=y.device)
        f_quad = torch.zeros((), dtype=y.dtype, device=y.device)
    else:
        P1 = P[:, :rankX]
        lambdanew = lambda_vals[:rankX].reshape(-1).clamp_min(0)

        Ptmp = P1 * torch.sqrt(lambdanew).unsqueeze(0)
        Fy = (Ptmp * Ptmp).sum(dim=1, keepdim=True)
        f_quad = lambdanew.pow(2).sum()

    f = 0.5 * f_quad - (b0.T @ y).squeeze()
    return f, Fy


def PCA(X, lambda_vals, P, b0, n):
    r = int((lambda_vals > 0).sum().item())

    if r == 0:
        X = torch.zeros((n, n), dtype=X.dtype, device=X.device)
    elif r == n:
        X = _symmetrize(X)
    elif r <= n // 2:
        lambda1 = torch.sqrt(lambda_vals[:r].reshape(-1).clamp_min(0))
        P1_scaled = P[:, :r] * lambda1.unsqueeze(0)
        X = P1_scaled @ P1_scaled.T
    else:
        lambda2 = torch.sqrt((-lambda_vals[r:].reshape(-1)).clamp_min(0))
        P2_scaled = P[:, r:] * lambda2.unsqueeze(0)
        X = X + P2_scaled @ P2_scaled.T

    X = _symmetrize(X)

    diagonal = torch.maximum(torch.diagonal(X).reshape(-1, 1), b0)
    X.diagonal().copy_(diagonal.reshape(-1))

    scale = torch.sqrt(b0 / diagonal)
    X = scale * X * scale.T
    X = _symmetrize(X)
    X.diagonal().copy_(b0.reshape(-1))
    return _symmetrize(X)


def omega_mat(P, lambda_, n):
    r = int((lambda_ > 0).sum().item())

    if r == 0:
        return torch.empty((0, n), dtype=P.dtype, device=P.device)
    if r == n:
        return torch.ones((n, n), dtype=P.dtype, device=P.device)

    s = n - r
    dp = lambda_[:r]
    dn = lambda_[r:]
    denominator = dp.abs() * torch.ones((1, s), dtype=P.dtype, device=P.device)
    denominator = denominator + torch.ones((r, 1), dtype=P.dtype, device=P.device) * dn.T.abs()
    denominator = denominator.clamp_min(torch.finfo(P.dtype).eps)
    return (dp * torch.ones((1, s), dtype=P.dtype, device=P.device)) / denominator


def Jacobian_matrix(x, Omega12, P, n):
    Ax = torch.zeros((n, 1), dtype=x.dtype, device=x.device)
    r, s = Omega12.shape

    if 0 < r < n:
        P1 = P[:, :r]
        P2 = P[:, r:]
        O12 = Omega12 * (P1.T @ (P2 * x))
        PO = (P1 @ O12) * P2
        hh = 2 * PO.sum(dim=1, keepdim=True)

        if r < n / 2:
            PP1 = P1 @ P1.T
            Ax = (PP1**2) @ x + hh + 1.0e-10 * x
        else:
            PP2 = P2 @ P2.T
            Ax = (
                x
                + (PP2**2) @ x
                + hh
                - 2 * x * torch.diagonal(PP2).reshape(-1, 1)
                + 1.0e-10 * x
            )
    elif r == n:
        Ax = (1 + 1.0e-10) * x

    return Ax


def pre_cg(b, tol, max_pcgs, c, Omega12, P, n):
    r = b.clone()
    n2b = torch.norm(b)

    if bool((n2b == 0).item()):
        zero = torch.zeros_like(b)
        return zero, 0, torch.zeros((), dtype=b.dtype, device=b.device), 0

    tolb = tol * n2b
    p1 = torch.zeros((n, 1), dtype=b.dtype, device=b.device)
    flag = 1
    iterk = 0
    relres = torch.tensor(float("inf"), dtype=b.dtype, device=b.device)

    z = r / c.clamp_min(torch.finfo(c.dtype).eps)
    rz1 = (r.T @ z).squeeze()
    rz2 = torch.ones((), dtype=b.dtype, device=b.device)
    d = z.clone()

    for k in range(1, max_pcgs + 1):
        if k > 1:
            beta = rz1 / rz2
            d = z + beta * d

        w = Jacobian_matrix(d, Omega12, P, n)
        denom = (d.T @ w).squeeze()
        iterk = k
        relres = torch.norm(r) / n2b

        if bool((denom <= 0).item()):
            d_norm = torch.norm(d).clamp_min(torch.finfo(d.dtype).eps)
            p1 = d / d_norm
            break

        alpha = rz1 / denom
        p1 = p1 + alpha * d
        r = r - alpha * w
        z = r / c.clamp_min(torch.finfo(c.dtype).eps)

        if bool((torch.norm(r) <= tolb).item()):
            relres = torch.norm(r) / n2b
            flag = 0
            break

        rz2 = rz1
        rz1 = (r.T @ z).squeeze()

    return p1, flag, relres, iterk


def precond_matrix(Omega12, P, n):
    r, s = Omega12.shape
    c = torch.ones((n, 1), dtype=Omega12.dtype, device=Omega12.device)

    if r > 0:
        if r < n / 2:
            H = P.T**2
            H12 = H[:r, :].T @ Omega12

            for i in range(n):
                value = torch.sum(H[:r, i]) ** 2
                value = value + 2.0 * (H12[i, :] @ H[r:n, i])
                c[i] = value.clamp_min(1.0e-8)
        elif r < n:
            H = P.T**2
            omega_complement = torch.ones_like(Omega12) - Omega12
            H12 = omega_complement @ H[r:n, :]

            for i in range(n):
                value = torch.sum(H[r:n, i]) ** 2
                value = value + 2.0 * (H[:r, i] @ H12[:, i])
                alpha = torch.sum(H[:, i])
                value = alpha**2 - value
                c[i] = value.clamp_min(1.0e-8)

    return c


def Mymexeig(X):
    X = _symmetrize(X)
    eigenvalues, eigenvectors = torch.linalg.eigh(X)
    sorted_indices = torch.argsort(eigenvalues, descending=True)
    lambda_sorted = eigenvalues[sorted_indices]
    P_sorted = eigenvectors[:, sorted_indices]
    return P_sorted, lambda_sorted.reshape(-1, 1)


def correlation(
    dis_t: torch.Tensor,
    fault_type: str,
    check_pd: bool = False,
    pd_eps: Optional[float] = None,
):
    device = dis_t.device
    output_dtype = dis_t.dtype if dis_t.is_floating_point() else torch.float32
    dis_work = _symmetrize(dis_t.to(torch.float64))
    dis_work.diagonal().zero_()
    sta_num = dis_work.shape[0]

    if fault_type == "strike_slip":
        corr_energy = torch.exp(-((dis_work / 13.15) ** 0.614))
        corr_miut = torch.exp(-((dis_work / 6.042) ** 0.449))
        corr_sigmat = torch.exp(-((dis_work / 2.161) ** 0.251))

        cor_miuf_intra = torch.exp(-((dis_work / 17.66) ** 0.693))
        cor_sigmaf_intra = torch.exp(-((dis_work / 3.569) ** 0.344))
        cross_cor_intra = -0.581 * torch.eye(
            sta_num, dtype=torch.float64, device=device
        )
    else:
        corr_energy = torch.exp(-((dis_work / 10.89) ** 0.605))
        corr_miut = torch.exp(-((dis_work / 7.963) ** 0.606))
        corr_sigmat = torch.exp(-((dis_work / 10.00) ** 0.410))

        cor_miuf_intra = torch.exp(-((dis_work / 12.56) ** 0.587))
        cor_sigmaf_intra = torch.exp(-((dis_work / 9.591) ** 0.584))
        cross_cor_intra = -0.602 * torch.eye(
            sta_num, dtype=torch.float64, device=device
        )

    joint_cor_intra = torch.cat(
        (
            torch.cat((cor_miuf_intra, cross_cor_intra), dim=1),
            torch.cat((cross_cor_intra, cor_sigmaf_intra), dim=1),
        ),
        dim=0,
    )

    tau = 1.0e-5
    tol = 2.3e-5
    b_joint = torch.ones((2 * sta_num, 1), dtype=torch.float64, device=device)
    b_single = torch.ones((sta_num, 1), dtype=torch.float64, device=device)

    joint_cor_intra, _ = CorrelationMatrix(
        joint_cor_intra,
        b_joint,
        tau=tau,
        tol=tol,
        enforce_pd=True,
        pd_eps=pd_eps,
        return_dtype=output_dtype,
    )
    corr_energy, _ = CorrelationMatrix(
        corr_energy,
        b_single,
        tau=tau,
        tol=tol,
        enforce_pd=True,
        pd_eps=pd_eps,
        return_dtype=output_dtype,
    )
    corr_miut, _ = CorrelationMatrix(
        corr_miut,
        b_single,
        tau=tau,
        tol=tol,
        enforce_pd=True,
        pd_eps=pd_eps,
        return_dtype=output_dtype,
    )
    corr_sigmat, _ = CorrelationMatrix(
        corr_sigmat,
        b_single,
        tau=tau,
        tol=tol,
        enforce_pd=True,
        pd_eps=pd_eps,
        return_dtype=output_dtype,
    )

    if check_pd:
        check_positive_definite(corr_energy, "corr_energy")
        check_positive_definite(corr_miut, "corr_miut")
        check_positive_definite(corr_sigmat, "corr_sigmat")
        check_positive_definite(joint_cor_intra, "joint_cor_intra")

    return corr_energy, corr_miut, corr_sigmat, joint_cor_intra
