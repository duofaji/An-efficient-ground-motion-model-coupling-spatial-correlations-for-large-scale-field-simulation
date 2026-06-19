# -*- coding: utf-8 -*-

import numpy as np
import torch
import argparse
from pathlib import Path
import gc
from distance_calculation import dis_sta, dis_src
from residual_calculation import residual
from tf_prediction_equation import tf_equation
from SRM_calculation import srm_cal

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate stochastic ground motion field using TFPSD model."
    )

    parser.add_argument("--mw", type=float, default=None, help="Moment magnitude")
    parser.add_argument("--src_lat", type=float, default=None, help="Source latitude")
    parser.add_argument("--src_lon", type=float, default=None, help="Source longitude")
    parser.add_argument("--src_depth", type=float, default=None, help="Source depth in km")
    
    parser.add_argument("--sta_lat", type=str, required=True, help="Path to station latitude txt file")
    parser.add_argument("--sta_lon", type=str, required=True, help="Path to station longitude txt file")
    parser.add_argument("--sta_vs30", type=str, required=True, help="Path to station Vs30 txt file")
    parser.add_argument("--rrup", type=str, default=None, help="Optional path to Rrup txt file. If not provided, epicentral distance will be calculated.")

    parser.add_argument("--dt", type=float, default=0.01, help="Time step in seconds")
    parser.add_argument("--duration", type=float, default=100.0, help="Duration in seconds")
    parser.add_argument("--f_min", type=float, default=0.01, help="Minimum frequency in Hz")
    parser.add_argument("--f_max", type=float, default=30.0, help="Maximum frequency in Hz")
    parser.add_argument("--fault_type", type=str, help="fault type of the earthquake")

    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device")
    parser.add_argument("--output", type=str, help="Output file path")

    return parser.parse_args()


def load_site_inputs(args):
    sta_lat = np.loadtxt(args.sta_lat, dtype=np.float32).ravel()
    sta_lon = np.loadtxt(args.sta_lon, dtype=np.float32).ravel()
    sta_vs30 = np.loadtxt(args.sta_vs30, dtype=np.float32).ravel()

    n_site = len(sta_lat)

    if not (len(sta_lon) == len(sta_vs30) == n_site):
        raise ValueError(
            "sta_lat, sta_lon, and sta_vs30 must have the same length. "
            f"Got lat={len(sta_lat)}, lon={len(sta_lon)}, vs30={len(sta_vs30)}"
        )

    if args.rrup is not None:
        rrup = np.loadtxt(args.rrup, dtype=np.float32).ravel()

        if len(rrup) != n_site:
            raise ValueError(
                "rrup must have the same length as station arrays. "
                f"Got rrup={len(rrup)}, n_site={n_site}"
            )

        distance_type = "rrup"

    else:
        if args.src_lat is None or args.src_lon is None:
            raise ValueError(
                "If --rrup is not provided, --src_lat and --src_lon must be provided "
                "to calculate epicentral distance."
            )

        rrup = dis_src(
            sta_lat,
            sta_lon,
            args.src_lat,
            args.src_lon,
            args.src_depth
        )

        distance_type = "epicenter_distance"

    return sta_lat, sta_lon, sta_vs30, rrup, distance_type


def load_model_coefficients(fault_type):
    project_dir = Path(__file__).resolve().parent.parent
    coeff_dir = project_dir / "model_coefficients" / fault_type

    if not coeff_dir.exists():
        raise FileNotFoundError(f"Coefficient directory not found: {coeff_dir}")

    coeffs = {
        "energy": np.load(coeff_dir / "c_energy.npy"),
        "miut": np.load(coeff_dir / "c_miut.npy"),
        "sigmat": np.load(coeff_dir / "c_sigmat.npy"),
        "miuf": np.load(coeff_dir / "c_miuf.npy"),
        "sigmaf": np.load(coeff_dir / "c_sigmaf.npy"),
    }

    return coeffs


def clear_memory():
    """
    Clear unused CPU and CUDA memory.

    Notes
    -----
    This function only releases objects that are no longer referenced.
    It cannot free tensors that are still stored in variables, lists,
    dictionaries, or returned outputs.
    """
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def main():
    args = parse_args()
    
    Mw = args.mw
    fault_type = args.fault_type
    sta_lat, sta_lon, Vs30, Rrup, distance_type = load_site_inputs(args)
    
    Mw = Mw*torch.ones((sta_lat.shape[0],), dtype = torch.float32).to(args.device)
    Rrup = torch.tensor(Rrup, dtype = torch.float32).to(args.device)
    Vs30 = torch.tensor(Vs30, dtype = torch.float32).to(args.device)
    
    dis_sta_km = dis_sta(sta_lat, sta_lon)
    dis_sta_km = torch.tensor(dis_sta_km, dtype = torch.float32).to(args.device)
    
    r_coeffs = residual(dis_sta_km, fault_type, args)
    
    clear_memory()
    
    coeffs = load_model_coefficients(fault_type)
    
    energy, miu_f, sigma_f, miu_t, sigma_t = tf_equation(fault_type, Mw, Rrup, Vs30, coeffs, r_coeffs)
    
    energy = torch.tensor(energy, dtype = torch.float32).to(args.device)
    miu_f = torch.tensor(miu_f, dtype = torch.float32).to(args.device)
    sigma_f = torch.tensor(sigma_f, dtype = torch.float32).to(args.device)
    miu_t = torch.tensor(miu_t, dtype = torch.float32).to(args.device)
    sigma_t = torch.tensor(sigma_t, dtype = torch.float32).to(args.device)
    
    dt = args.dt
    duration = args.duration
    f_min = args.f_min
    f_max = args.f_max
    output_file = args.output
    
    srm_cal(output_file, energy, miu_f, sigma_f, miu_t, sigma_t, f_min, f_max, dt, duration)


if __name__ == "__main__":
    main()