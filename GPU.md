# GPU training and validation

No model or GPU execution was performed locally during source preparation. These commands are supplied for a target training machine.

## Installation

Use Python 3.10+ and a CUDA-enabled PyTorch build matching the target hardware and driver. One baseline matching the earlier repository packages is Python 3.10/3.11 with Torch 2.5.1 and CUDA 12.1 wheels:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-gpu.txt
```

The pins provide a software baseline, not evidence of a tested environment. For newer GPU architectures, select a supported build from the [official PyTorch selector](https://pytorch.org/get-started/locally/) and install `requirements.txt` instead of the baseline pins. Archived commands are on the [previous-versions page](https://pytorch.org/get-started/previous-versions/).

No custom scan operator or compiled extension is required by MSR-cGAN. It uses standard convolutions, transposed convolutions, BatchNorm, GroupNorm, PReLU and tensor operations.

## Starting commands

Prepare dataset manifests as explained in [README.md](README.md), then edit `gpu_config.json`:

```bash
python gpu.py doctor
python gpu.py train --dry-run
python gpu.py train
python gpu.py train --device cuda:1 --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/inria/manifests/val.json
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image data/example.tif
```

`gpu.py` requires an explicit CUDA-capable device and never silently falls back to CPU. `doctor` reads device properties; `doctor --probe` additionally opts into a tiny matrix forward/backward diagnostic, not model validation. `--dry-run` prints the native command without importing Torch, checking GPUs, or reading datasets. The launcher resolves relative command-line paths from the repository root. Config-internal paths resolve relative to the config file.

## Memory and precision

The GPU starting profile keeps the full configured generator/critic widths, with batch 2, 256x256 crops, FP32 and zero DataLoader workers. The two independent GAN phases keep a single network trainable at a time and release stale gradients for the frozen network. This is not a measured fit guarantee and does not reproduce the paper's larger-batch sampling protocol.

First reduce `training.batch_size` if memory is insufficient. Smaller crops, channel widths, recurrence counts or attention settings change the experiment and must be reported. Tiled inference places full-scene probability accumulation on CPU; host RAM is still required to decode and accumulate large scenes.

`--precision fp16` and `--precision bf16` are opt-in. Loss reductions and generator output probabilities use FP32. Generator and discriminator have independent AMP scalers; gradients are unscaled before clipping. BF16 requires hardware/build support. Numerical agreement and stability have not been tested for this release. Use FP32 to investigate nonfinite values, mask-ID issues or unstable training.

## Training and resume

`best.pt` and `last.pt` store both model states, both optimizers/schedulers/scalers and RNG state. Resume is at epoch boundaries and requires the original schedule and settings. Do not change `--epochs` when resuming. Dataset locations may be relocated, but semantics and scene splits must remain identical. Cross-version/device bitwise reproducibility is not promised.

The default epoch has a complete G pass followed by a complete D pass, matching the structure of the paper's Table 1. Optional per-batch alternation must be selected explicitly. During G updates, D parameters are frozen while gradients still flow through D to G. During D updates, G is in eval mode and its outputs are detached, protecting G's BatchNorm state.

## Target-machine numerical checks

These checks execute a compact GAN and were not run locally:

```bash
python tools/check_runtime.py --device cuda:0
python tools/check_runtime.py --device cuda:0 --precision fp16
```

They cover finite gradients, G/D parameter and BatchNorm isolation, odd-size outputs, attention ranges, ignored-pixel loss behavior, tiled probability ranges and checkpoint serialization. Passing them would not establish dataset accuracy or reproduce paper metrics.
