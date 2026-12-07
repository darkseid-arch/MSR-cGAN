# Interactive and model demos

## Offline viewer

Download [demo.html](demo.html) and open it locally. GitHub shows HTML source in its file viewer; download the file first. No server, internet or Python environment is needed to inspect the initial method illustration.

The default view immediately displays a real aerial image from the supplied paper. Select among four Inria examples from Figure 6 and four Massachusetts Buildings examples from Figure 7. Images and published reference panels are embedded directly into the HTML; no upload, network request, dataset download or model execution is needed to see them. Attribution and processing details are recorded in [assets/real_imagery/README.md](assets/real_imagery/README.md).

Published reference panels are shown as qualitative illustrations. They are reduced-resolution figure extracts with publication compression, so the viewer does not use them to compute metrics. The prediction panel remains empty until actual model output is supplied. This viewer never substitutes a reference panel for a model output. Move the threshold slider only after actual probabilities are present; switch between building overlays, probabilities, binary masks and error maps. PNG export saves the current prediction view when a prediction exists.

Load files in this order:

1. An input RGB image.
2. An aligned grayscale binary reference PNG.
3. The actual float32 `probability.npy` exported by `run.py predict`, or a grayscale probability PNG.

All dimensions must match. NumPy input must be little-endian float32, two-dimensional H,W, C-order, with finite values in [0,1]. Probability PNG values are divided by 255 and have limited precision. Reference values 1/255 mean building, 0 means background; optional 128 is ignored by the viewer. Input files remain in the browser. Reported metrics cover the currently loaded pair only, not a benchmark dataset.

## Actual compact-model demo

On the target machine, after installing dependencies:

```bash
python demo.py --device cuda:0 --epochs 5
```

This separate script generates eight procedural training scenes (seeds 21-28), two validation scenes (801-802), and two held-out test scenes (901-902). It trains the compact GAN, chooses the generator checkpoint using validation building IoU, and exports an actual probability map for seed 901. That test seed is not used for training or checkpoint selection. This optional model exercise remains separate from the viewer's default real-figure examples; it does not train on those figure extracts.

The complete five-level generator and both critic branches are retained. Channel width starts at 8 for each network, compared with 64 in the full configuration. Recurrence count remains 2, and all three groups of attention kernels 3/5/7 remain enabled. The demo uses 64x64 crops, batch 2, five configurable epochs and SGD with learning rate 1e-3. These are reduced software demonstration settings; they are not a paper experiment and do not guarantee good extraction after five epochs.

Open `artifacts/demo/MSR-cGAN_Demo.html` after execution. It embeds actual float32 generator probabilities and the procedural reference for interactive threshold inspection. Logs, manifests, both-network checkpoints and prediction arrays are saved alongside it. No model demo or inference was run locally during preparation, so no pretrained checkpoint or generated prediction is bundled.
