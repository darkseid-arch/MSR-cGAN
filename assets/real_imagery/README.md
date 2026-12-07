# Real aerial imagery examples

These eight image/reference pairs are extracted from Figures 6 and 7 of the supplied article:

Zhen Wang, Nan Xu, Buhong Wang, Yaohui Liu and Shanwen Zhang (2022), *Urban building extraction from high-resolution remote sensing imagery based on multi-scale recurrent conditional generative adversarial network*, GIScience & Remote Sensing, 59(1), 861-884. [DOI](https://doi.org/10.1080/15481603.2022.2076382).

- `inria_01.png` through `inria_04.png`: real imagery from Figure 6, identified in the article as Inria Aerial Image Labeling examples.
- `massachusetts_01.png` through `massachusetts_04.png`: real imagery from Figure 7, identified as Massachusetts Buildings examples.
- Corresponding `_reference.png` files are extracted published reference panels, not original benchmark annotation files.

The article states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution must be retained. Changes: individual panels extracted from the embedded publication figures; CMYK imagery converted to RGB PNG and reference panels to grayscale PNG. No AI-generated imagery or model inference is involved. Original dataset licensing remains separate from reproduction of these published figures.

These reduced-resolution, JPEG-compressed publication examples are for visual illustration. They must not be treated as raw benchmark tiles, used as evaluation ground truth, or presented as newly generated predictions. The default viewer disables metrics for the published reference panels. Use original dataset imagery/labels and actual model probabilities for evaluation.

[provenance.json](provenance.json) records page/figure identities, panel coordinates, dimensions, source-image hashes and processing details. The HTML viewer embeds copies so it works as a standalone offline file.
