# MSR-cGAN: Multi-Scale Recurrent Conditional GAN

PyTorch code accompanying **Urban building extraction from high-resolution remote sensing imagery based on multi-scale recurrent conditional generative adversarial network**.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Validation](#validation-status) | [Citation](#citation)

## Overview

MSR-cGAN extracts binary building masks using a recurrent residual encoder-decoder generator, multi-scale attention-gated skip connections, and a conditional adversarial network with two parallel branches. Training combines an adversarial objective with pixelwise L1 supervision. Evaluation and inference require only the generator.

This package includes model code, alternating GAN training, full checkpoint resumption, original-size metrics, overlapping tiled inference, binary label readers, manifest/split/patch tools, GPU configuration, an offline viewer and a compact model demo. All code and documentation are in English.

The attachment does not specify every architectural or optimization setting. [Implementation notes](docs/IMPLEMENTATION.md) record the choices made here and conflicts in the published settings. This newly prepared source package does not claim byte-for-byte equivalence to unavailable historical source, reproduced paper results, or a tested GPU environment. No trained weights are bundled.

## Interactive demo

Download the repository and open [demo.html](demo.html) locally. The default view immediately shows a real Inria aerial image from Figure 6 of the paper. A selector switches between eight real image examples from Inria (Figure 6) and Massachusetts Buildings (Figure 7). Images and their published reference panels are embedded, so the HTML works offline without uploading a file or downloading a dataset. See [image sources and attribution](assets/real_imagery/README.md).

The reference panels are reduced-resolution publication illustrations, not original benchmark annotations; metrics are disabled for them. The prediction panel stays empty until actual model output is loaded. No reference-as-prediction substitution is used.

The viewer supports threshold adjustment, probability/mask/overlay/error views, pair-level IoU/precision/recall/F1, and PNG export. Load an image, a grayscale reference, and an actual `probability.npy` from `run.py predict`. Files stay in the browser.

To generate real compact-model predictions on a target GPU:

```bash
python demo.py --device cuda:0 --epochs 5
```

Open `artifacts/demo/MSR-cGAN_Demo.html`. The demo retains all five generator encoder stages, four attention/decoder stages and both critic branches, with smaller widths and procedural data. It is not a benchmark experiment. This model demo was not run locally. See [DEMO.md](DEMO.md).

## Method

| Paper component | Implementation | Source |
| --- | --- | --- |
| Recurrent residual convolution, Fig. 3 / Eq. 1 | Three Conv/BN/ReLU stages with shared recurrent weights across time, 1x1 compression and residual output | [model.py](msrcgan/model.py) |
| Attention gates, Fig. 4 / Eqs. 2-5 | Additive encoder/decoder projections, PReLU, repeated 3/5/7 spatial kernels and bounded attention coefficients | [model.py](msrcgan/model.py) |
| Generator, Figs. 1-2 | Five scales, four max-pooling operations, transposed-convolution upsampling, attention skips and a 1x1 binary output head | [model.py](msrcgan/model.py) |
| Conditional critic, Fig. 5 | Two parallel branches with two downsampling and three convolution stages, GroupNorm, LeakyReLU(0.2) and 1x1 fusion | [model.py](msrcgan/model.py) |
| Adversarial + L1, Eqs. 7-10 | Logistic conditional GAN losses and masked pixel L1; optional feature matching is off by default | [losses.py](msrcgan/losses.py) |
| Alternating optimization, Table 1 | Full generator pass then discriminator pass per epoch, with explicit frozen network parameters | [engine.py](msrcgan/engine.py) |

The generator receives the image only. Reference masks provide supervision and real critic examples; they are never an inference input. Both critic branches process both real and generated conditioned pairs so branch identity cannot trivially reveal whether a pair is real or fake.

## Installation

Use Python 3.10+ and a suitable PyTorch build. Install the CUDA build matching the target GPU and driver before the remaining dependencies. See [GPU.md](GPU.md).

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
```

The model uses standard PyTorch operations; no custom CUDA extension, torchvision model download or pretrained backbone is required. Native commands accept `--device cpu` when CPU execution is explicitly wanted. The default device is `cuda:0`; requested CUDA devices never silently fall back to CPU.

## Data preparation

Obtain the [Inria Aerial Image Labeling dataset](https://project.inria.fr/aerialimagelabeling/) and [Massachusetts Buildings dataset](https://www.cs.toronto.edu/~vmnih/data/) separately under their own terms. No benchmark imagery is included.

Each split is a nonempty JSON manifest with paths relative to the manifest file:

```json
[
  {"image": "../images/austin1.tif", "mask": "../labels/austin1.tif", "group": "austin1"}
]
```

`group` identifies the original source scene. Split scene groups before cropping. All patches from one source must retain the same group. Training rejects duplicate paths within a split and shared image paths, mask paths or groups across train/validation/optional test. Supply verified scene IDs; the exact paper split is not supplied in the attachment.

Build matching-stem manifests and make a source-group split:

```bash
python prepare_data.py manifest --images data/inria/images --masks data/inria/labels --image-glob "**/*.tif" --mask-extension .tif --output data/inria/all.json
python prepare_data.py split --manifest data/inria/all.json --val-fraction 0.2 --test-fraction 0.1 --output data/inria/manifests
```

The helper's default 70/20/10 proportions operate on source groups; they do not reconstruct the paper's unpublished patch identities. Use the official Massachusetts train/validation/test folders when following the original benchmark protocol. Adjust image glob/extensions and mask suffix to your files. For precomputed patches use `--group-regex` with a capture group for the original scene ID.

Optional patch export preserves source files and group IDs:

```bash
python prepare_data.py tile --manifest data/inria/manifests/train.json --size 1000 --stride 1000 --output data/inria/patches/train
```

This produces a new `manifest.json` and lossless HWC image/HW mask `.npy` files. Point the training config at the generated manifest; export each split separately. The tile exporter refuses to overwrite existing patch files. For Massachusetts use `--size 300 --stride 300` if that is your chosen sampling protocol. See [DATASETS.md](docs/DATASETS.md).

### Binary labels and input bands

Default masks use `0=background` and `255=building`; **255 is not ignored**. For 0/1 masks set `foreground_values: [1]`. Ignore IDs must be explicitly listed in `ignore_values` and must be disjoint from foreground/background. Unknown values are rejected, rather than thresholded silently. Replicated grayscale RGB masks are accepted; colored class palettes are not guessed.

Images are HWC PNG/JPEG/TIFF/NumPy arrays with explicit `channels` selection. `image_scale: 255` assumes 8-bit radiometry. The reader rejects nonfinite or out-of-range values after scaling. Generator and discriminator normalization is saved in the checkpoint. No implicit multispectral RGB conversion or geographic reprojection is performed.

## Training

The first settings paragraph in Section 4.3 specifies SGD, batch size 24, 200 epochs, learning rate `1e-4` for 150 epochs and exponential decay afterward. A later sentence instead states learning rate `1e-3`, halving every 15 epochs and batch size 64. Both are available as separately named configurations; the source does not assert that one resolves the published inconsistency.

```bash
python run.py train --config configs/inria.json --device cuda:0
python run.py train --config configs/massachusetts.json --device cuda:0
python run.py train --config configs/inria_alternate_schedule.json --device cuda:0
```

The primary Inria profile uses 1000x1000 crops; Massachusetts uses 300x300. The GPU starting profile reduces crops to 256x256 and batch size to 2, retaining the configured model widths:

```bash
python gpu.py train
python gpu.py train --precision fp16
python gpu.py train --resume artifacts/gpu/last.pt
```

The default update order follows Table 1: one generator pass followed by one discriminator pass per epoch. `update_order: "batch"` is an optional alternate protocol that performs G then D for each batch. The frozen discriminator still passes gradients to generator outputs during G updates. During D updates the generator is detached and in evaluation mode, preventing unintended BatchNorm updates.

Checkpoints contain both networks, both SGD optimizers, both schedulers, both AMP scalers, resolved configuration, normalization, epoch/best validation IoU and Python/NumPy/Torch/CUDA/DataLoader RNG states. Resume is at epoch boundaries with the same architecture, schedule, precision, data semantics, batch size and augmentation settings. `best.pt` is selected by validation building IoU; `last.pt` is the latest epoch. Per-epoch training losses and validation counts are in `history.jsonl`.

The paper does not give the numeric L1 penalty, recurrence count, complete width sequence or exponential decay factor. Defaults and initialization details are explicitly listed in [implementation notes](docs/IMPLEMENTATION.md).

## Evaluation

Evaluate a held-out manifest using the selected generator checkpoint:

```bash
python gpu.py validate --checkpoint artifacts/gpu/best.pt --manifest data/inria/manifests/val.json --output artifacts/inria_val.json
python run.py evaluate --checkpoint artifacts/inria/best.pt --manifest data/inria/manifests/val.json --device cuda:0 --size 1000 --overlap 200 --mode tile
```

Metrics aggregate foreground TP/FP/FN/TN over every valid pixel in the manifest, then compute IoU, precision, recall, F1 and accuracy. Undefined ratios are `null`; empty foreground does not fabricate a perfect IoU. Predictions are restored to original scene size. Tiled inference keeps full-image accumulation on CPU and moves one tile at a time to the GPU.

`--mode resize` resizes the whole scene to the requested square before restoring probabilities; it is a different evaluation protocol from tiling. Choose a threshold using validation data, then keep it fixed on the held-out test set. No test-set threshold fitting is performed automatically.

## Inference

```bash
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image data/example.tif --output artifacts/example
```

Outputs: float32 `probability.npy`, 8-bit `probability.png`, binary `mask.png` (0/255), `overlay.png` and `metadata.json`. The overlay uses the first three selected bands and may be false color. The discriminator is not constructed or required for prediction.

## Repository structure

```text
msrcgan/                 Models, losses, data, GAN engine, metrics and inference
configs/                 Inria, Massachusetts and alternate schedule profiles
docs/                    Dataset and paper-to-code implementation details
tools/check_source.py    Dependency-free static checks
tools/check_runtime.py   Explicit numerical checks for the target machine
run.py                   Train / evaluate / predict
prepare_data.py          Manifests, source-group splitting and patch export
gpu.py                   Consistent CUDA launcher and diagnostics
demo.py                  Compact full-GAN procedural demonstration
demo.html                Offline building extraction viewer
```

## Validation status

Model code is checked statically: Python AST parsing, local imports, configuration/command consistency, documentation links and English text. Demo JavaScript syntax is checked, and the real-imagery viewer has also been opened in a browser to verify the default view and all eight sample selections. This browser check executes viewer JavaScript only. No model, training, inference, GPU probe, numerical model runtime check or benchmark was run locally. Runtime correctness, memory use, convergence and paper-result reproduction remain unverified. See [VALIDATION.md](VALIDATION.md).

## Citation

```bibtex
@article{wang2022msrcgan,
  author = {Wang, Zhen and Xu, Nan and Wang, Buhong and Liu, Yaohui and Zhang, Shanwen},
  title = {Urban building extraction from high-resolution remote sensing imagery based on multi-scale recurrent conditional generative adversarial network},
  journal = {GIScience \& Remote Sensing},
  volume = {59},
  number = {1},
  pages = {861--884},
  year = {2022},
  doi = {10.1080/15481603.2022.2076382}
}
```

## License

Source code is distributed under the [MIT License](LICENSE). Dataset terms, article licensing and third-party package licenses remain separate. See [THIRD_PARTY.md](THIRD_PARTY.md).
