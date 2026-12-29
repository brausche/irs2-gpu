# irs2-gpu

**Bernard J. Rauscher**
*Rauscher Scientific LLC*

A fast GPU implementation of Improved Reference Sampling and Subtraction (IRS²).

## Overview

`irs2_gpu` is an independent GPU implementation of Improved Reference Sampling and
Subtraction (IRS², pronounced "IRS-square") for Teledyne HxRG near-infrared detectors.
IRS² uses the reference pixels and reference output optimally, in a least-squares
sense, to remove correlated read noise. It is described in:

> Rauscher, Bernard J., Richard G. Arendt, D. J. Fixsen, et al. "Improved Reference
> Sampling and Subtraction: A Technique for Reducing the Read Noise of Near-Infrared
> Detector Systems." *PASP* 129, no. 980 (2017): 105003.
> https://doi.org/10.1088/1538-3873/aa83fd

If you use this software, please cite that paper. Throughout the software, we occasionally
refer to this publication as the "IRS²" paper and similar.

The reference implementation of IRS² is the refpix step of the JWST Science
Calibration Pipeline, used for NIRSpec. This package is not part of, affiliated with,
or a replacement for that pipeline. It is provided as is, under the MIT License,
without any commitment to support or maintenance. For help adapting IRS² to your
detector system, contact Rauscher Scientific LLC (https://rauscherscientific.com).

## History and contributions

IRS² was invented for JWST NIRSpec. Its development was a team effort:

- **Harvey Moseley** first realized that the horizontal banding was probably stationary noise, and that a Wiener filter should be used.
- **Dale Fixsen** first derived the IRS² equations.
- **Rick Arendt** wrote the first prototype, in IDL.
- **Bernard J. Rauscher** led the overall effort for JWST NIRSpec.

This package is a new, GPU-accelerated implementation by Bernard J. Rauscher,
Rauscher Scientific LLC.

## Installation

```bash
git clone https://github.com/brausche/irs2-gpu.git
cd irs2-gpu
pip install -e .                 # CPU only
pip install -e ".[gpu-cuda12]"   # with GPU support, CUDA 12
pip install -e ".[gpu-cuda13]"   # with GPU support, CUDA 13
```

This also installs
[rauscher-scientific-tools](https://github.com/brausche/rauscher-scientific-tools),
which it builds on, directly from GitHub.

### Developing rauscher-scientific-tools at the same time

Installing as above replaces an editable install of rauscher-scientific-tools with a
copy from GitHub, so changes in your own clone would stop taking effect. Afterwards,
reinstall your clone without touching its dependencies:

```bash
cd ../rauscher-scientific-tools
pip install -e . --no-deps
```

## GPU / CPU convention

Every function runs on the device that holds its input: CuPy arrays are processed on
the GPU, NumPy arrays on the CPU. Move data with `irs2_gpu.to_gpu` and `irs2_gpu.to_cpu`;
`irs2_gpu.HAS_GPU` reports whether a GPU was found. These helpers come from
rauscher-scientific-tools.

Set `RSTOOLS_FORCE_CPU=1` before importing to disable the GPU even when one is
available.

## Testing

```bash
pip install -e ".[test]"
pytest
```

GPU tests, including CPU/GPU agreement checks, run only on machines with a CUDA GPU.
