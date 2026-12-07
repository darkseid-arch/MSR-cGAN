# Dependencies and attribution

This source uses PyTorch, NumPy, Pillow and tifffile. Their own licenses apply independently. No third-party model weights, compiled CUDA extension, original dataset archive, source PDF or user credential is included. Published real-image panels from the supplied article are included for the offline viewer under the article's CC BY 4.0 publication license; see [image attribution](assets/real_imagery/README.md). The code MIT license does not override the panels' attribution requirements or original dataset terms.

The GAN model and method-specific modules are prepared from the supplied MSR-cGAN article (DOI 10.1080/15481603.2022.2076382). General GPU launcher, mixed-precision helper and manifest-reading conventions share code maintained in the owner's previous repository packages. This does not establish equivalence to an archived original implementation; documented completion choices are in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).

The article's publication license and Inria/Massachusetts dataset terms are separate from the code's MIT license. Obtain datasets from their maintainers. No automatic acceptance of dataset agreements, checkpoint download or dataset redistribution is performed.
