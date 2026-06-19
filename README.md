# Efficient Ground Motion Field Simulation with Spatial Correlations

This repository provides a Python implementation of an efficient stochastic ground motion field simulation model that couples time-frequency power spectral density modeling with spatial correlations. The model is developed for rapid large-scale simulation of spatially correlated ground motion time histories under a given earthquake scenario.

The method is based on the following paper:

> Fang, W., Cui, X., Ji, D., & Zhai, C.
> **An efficient ground motion model coupling spatial correlations for large-scale field simulation**.
> *Soil Dynamics and Earthquake Engineering*, 199, 109696.
> DOI: [10.1016/j.soildyn.2025.109696](https://doi.org/10.1016/j.soildyn.2025.109696)

## Overview

Large-scale ground motion field simulation is important for post-earthquake emergency response, regional seismic risk assessment, and urban resilience analysis. Conventional physics-based numerical simulations can be computationally expensive for large spatial domains, while many stochastic ground motion models are designed for single-site simulations and do not explicitly consider spatial variability across a field.

This project implements a stochastic ground motion field simulation framework that consists of two main components:

1. **A five-parameter time-frequency power spectral density (TFPSD) model**
   The non-stationary time-frequency characteristics of ground motion acceleration time histories are represented using five parameters: total energy, temporal envelope parameters, and spectral envelope parameters.

2. **A spatial correlation model for TFPSD residuals**
   Spatially correlated intra-event residuals are introduced to generate realistic ground motion fields in which nearby sites have correlated time-frequency characteristics.

The model predicts TFPSD parameters from common earthquake and site parameters, including:

* Moment magnitude, `Mw`
* Rupture distance, `Rrup`
* Time-averaged shear-wave velocity in the upper 30 m, `Vs30`

The generated output is a set of acceleration time histories at user-specified stations or grid points.

## Installation

Clone the repository:

```bash
git clone https://github.com/duofaji/An-efficient-ground-motion-model-coupling-spatial-correlations-for-large-scale-field-simulation.git
```

Create a Python environment and install dependencies:

```bash
pip install numpy scipy torch tqdm h5py
```

If GPU acceleration is available, please install a CUDA-compatible version of PyTorch following the official PyTorch installation instructions.

## Input Files

The model requires station or grid-point information in text format.

### Station latitude

`sta_lat.txt`

```text
32.1234
32.1567
32.1890
...
```

### Station longitude

`sta_lon.txt`

```text
-115.1234
-115.1567
-115.1890
...
```

### Site Vs30

`sta_vs30.txt`

```text
760.0
520.0
430.0
...
```

### Rupture distance

`rrup.txt`

```text
12.5
18.3
25.7
...
```

All input files should have the same number of rows. Each row corresponds to one station or grid point.

If `--rrup` is provided, the model uses the rupture distance directly. If `--rrup` is not provided, the code can calculate the hypocentral distance from the station coordinates and source location and use it as the source-to-site distance.

## Quick Start

A test case is provided for the 2010 Mw 7.2 El Mayor-Cucapah earthquake. Run the following command:

```bash
python main.py \
    --mw 7.2 \
    --src_lat 32.3 \
    --src_lon -115.267 \
    --src_depth 5.5 \
    --sta_lat ../test_sample/El_Mayor_Cucapah/sta_lat.txt \
    --sta_lon ../test_sample/El_Mayor_Cucapah/sta_lon.txt \
    --sta_vs30 ../test_sample/El_Mayor_Cucapah/sta_vs30.txt \
    --rrup ../test_sample/El_Mayor_Cucapah/rrup.txt \
    --fault_type strike_slip \
    --output ../test_sample/El_Mayor_Cucapah/wave.hdf5
```

On Windows PowerShell, the same command can be written as one line:

```powershell
python main.py --mw 7.2 --src_lat 32.3 --src_lon -115.267 --src_depth 5.5 --sta_lat ../test_sample/El_Mayor_Cucapah/sta_lat.txt --sta_lon ../test_sample/El_Mayor_Cucapah/sta_lon.txt --sta_vs30 ../test_sample/El_Mayor_Cucapah/sta_vs30.txt --rrup ../test_sample/El_Mayor_Cucapah/rrup.txt --fault_type strike_slip --output ../test_sample/El_Mayor_Cucapah/wave.hdf5
```

The simulated acceleration time histories will be saved to:

```text
../test_sample/El_Mayor_Cucapah/wave.hdf5
```

## Output

The output file is saved in HDF5 format. It contains simulated acceleration time histories for the input stations or grid points.

The acceleration time histories are generated using the spectral representation method based on the predicted TFPSD parameters and spatially correlated residual fields.

## Notes and Applicability

The model was developed using selected strong-motion records from the NGA-West2 database. The main application range of the model follows the data selection and modeling assumptions in the associated paper.

Important notes:

* The model is mainly developed for free-field ground motion records.
* The main text focuses on strike-slip earthquakes, with reverse-fault scenarios considered separately.
* The model uses `Mw`, `Rrup`, and `Vs30` as primary explanatory variables.
* Near-fault pulse-like ground motions are not the primary target of this model.
* When detailed rupture distance is unavailable, hypocentral distance may be used as an approximation, but this can introduce additional uncertainty.

## Citation

If you use this code or model in your research, please cite:

```bibtex
@article{TFPSDSpatialCorrelation,
  title   = {An efficient ground motion model coupling spatial correlations for large-scale field simulation},
  author  = {Fang, Wenji and Cui, Xizhong and Ji, Duofa and Zhai, Changhai},
  journal = {Soil Dynamics and Earthquake Engineering},
  volume  = {199},
  pages   = {109696},
  year    = {2025},
  doi     = {10.1016/j.soildyn.2025.109696}
}
```

## Contact

For questions, please contact:

Duofa Ji
Email: jiduofa@hit.edu.cn
