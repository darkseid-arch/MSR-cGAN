# Dataset and split conventions

## Sources

- [Inria Aerial Image Labeling](https://project.inria.fr/aerialimagelabeling/)
- [Massachusetts Buildings, original dataset page](https://www.cs.toronto.edu/~vmnih/data/)

The original Massachusetts page distinguishes Buildings from Roads. Its Buildings imagery indices list [137 training images](https://www.cs.toronto.edu/~vmnih/data/mass_buildings/train/sat/index.html), [4 validation images](https://www.cs.toronto.edu/~vmnih/data/mass_buildings/valid/sat/index.html), and [10 test images](https://www.cs.toronto.edu/~vmnih/data/mass_buildings/test/sat/index.html). The supplied article instead describes 1,171 original Massachusetts images and an expanded collection of 5,540 patches. Do not assume those manuscript counts identify the original Buildings split or download the Roads dataset to force a count match. The archive must be identified by its actual image/label content and provenance.

The article reports 180 Inria images, 1000x1000 patching, and 3150/900/450 patch counts, but does not provide the source-scene identities or patch coordinates for each split. Massachusetts fixed-position offsets and augmentation details are also incomplete. This source does not invent those identities or exact expanded collections.

## Scene isolation

1. Obtain your own image/mask pairs.
2. Define train, validation and test scene lists, retaining official splits where relevant.
3. Give each original source a stable `group` ID.
4. Export patches separately within each split, retaining that group for every derived patch.
5. Select checkpoints and thresholds using validation data only.

The helper `split` command partitions whole groups; fractions are approximate when group counts are small. It is a software convenience, not a reconstructed paper split. Exact path/group checks cannot detect a wrongly assigned group, renamed duplicate content or geographic overlap between different source files. Check these using your own provenance.

## Images and labels

Images are HWC arrays. PNG/JPEG are read with Pillow, TIFF with tifffile, NumPy with `allow_pickle=False`. Explicit `channels` selects input bands; `image_scale` maps radiometry into [0,1]. Invalid ranges and nonfinite values are rejected. CHW conversion, geospatial reprojection, nodata inference and arbitrary band remapping are not guessed.

Default raw binary masks: background `[0]`, building `[255]`, ignore `[]`. A value of 255 is a foreground label here, unlike multiclass segmentation repositories that often reserve it as ignore. For 0/1 masks use foreground `[1]`. For an explicit void ID such as 128 use `ignore_values: [128]`, excluding that value from the other sets. Unknown IDs raise an error. Replicated grayscale RGB masks may be loaded; non-grayscale RGB labels require an explicit prior conversion.

Training returns a separate valid mask, pads small inputs without creating labeled background, crops image/mask/valid synchronously, and applies configured horizontal/vertical flips and translation to all three. Padded/ignored pixels are excluded from pixel loss and dataset metrics. The critic zeros the corresponding image/mask regions identically for real and generated pairs and uses valid-area weights, rather than claiming exact receptive-field ignore erosion.

## Patch export

The generic `tile` adapter writes lossless `.npy` image/mask patches into a new directory, plus a manifest. It never edits the original imagery or overwrites existing patch files. The final position is aligned to the image edge so boundary pixels are retained; this can overlap the preceding patch for nondivisible dimensions. An image smaller than the requested tile yields a smaller patch, subsequently padded with invalid pixels by the training loader.

Output patches retain source `group` values. The adapter does not claim to reproduce the article's unspecified Massachusetts four-position/random-window augmentation. It writes no georeferencing metadata into NumPy arrays; retain original sources and filenames for geospatial workflows.

## Evaluation

Metrics aggregate valid-pixel TP/FP/FN/TN over the full manifest. IoU, precision, recall and F1 refer to the building foreground. Undefined denominators yield JSON `null`, not invented perfect scores. There is no boundary erosion, component filtering or test-specific threshold tuning. Tiled averaging and whole-scene resizing are separate inference protocols and must be reported.

Pixel masks and probability arrays contain no map projection information. Benchmark server submission and geospatial export requirements must be handled separately for the chosen dataset.
