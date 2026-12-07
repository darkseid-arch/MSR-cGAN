# Validation status

Source preparation follows a static-only constraint. The following checks do not import or execute model modules:

- Python source parsing with `ast`.
- Local import-target and declared-dependency inspection.
- JSON configs, model-field names, raw-mask semantics and GPU command targets.
- Local documentation links, balanced Markdown fences and English text.
- Offline viewer JavaScript syntax via Node's parser, without execution.
- Source copy and ZIP file-content hashing.

The default real-imagery viewer was also opened in a browser, and all eight Inria/Massachusetts sample selections were verified. The real images loaded, the prediction panel stayed empty, and metric values stayed absent. This check executes the browser viewer only.

No model forward/backward pass, optimizer step, inference, training, model-demo generation, CUDA probe, numerical model runtime check or benchmark evaluation was run locally. Runtime correctness, GPU memory requirements, numerical stability, convergence and paper-result reproduction remain unverified.

`python tools/check_source.py` repeats the dependency-free static checks. `tools/check_runtime.py` is provided for explicit execution on the target machine and runs a compact GAN. It checks parameter/normalization isolation between GAN phases, finite gradients, output shapes, attention ranges, ignored-pixel loss, tiled probabilities and checkpoint serialization. Those runtime checks were not executed during this release preparation.

No dataset accuracy, latency, parameter/FLOP count or pretrained weight is claimed by this package. The initial offline viewer displays genuine aerial imagery and qualitative reference panels extracted from the paper's Figures 6/7. It keeps model predictions absent and metrics disabled for those compressed figure references. Actual predictions appear only after a user runs the model demo or loads a model output.
