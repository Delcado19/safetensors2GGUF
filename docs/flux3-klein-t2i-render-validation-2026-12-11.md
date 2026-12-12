# FLUX.3 Klein T2I render validation

The user approved every rendered variant of `flux3_image_klein_sd_bf16.safetensors`
in the fixed-seed `image_flux3_klein_t2i.json` comparison. The BF16 reference
had usable leg anatomy for the comparison. The earlier reference-image edit
run had an extra leg in BF16 and is outside this approval.

The 1184 x 1776 T2I workflow used seed `639131779922381`, 50 Euler/simple
steps, CFG 3.5 and denoise 1. The prompt upsampler was off. The
Qwen3-VL-4B abliterated encoder and FLUX.2 VAE stayed fixed across all ten
renders. GGUF Q4_K_M used the pinned Molbal `UnetLoaderGGUF`.

| Format | Bytes | Workbench result |
| --- | ---: | --- |
| BF16 | 11,097,404,512 | Reference |
| F16 | 11,097,407,328 | Verified |
| F16_MIXED | 11,097,407,416 planned | Larger than source |
| FP8 | 5,549,606,708 | Verified |
| FP8_MIXED | 5,549,977,776 | Verified |
| INT8 | 5,555,728,856 | Verified |
| INT8_MIXED | 5,556,099,400 | Verified |
| INT4_CONVROT_MIXED | 2,782,354,288 | Verified |
| NVFP4 | 3,122,438,996 | Verified |
| NVFP4_MIXED | 3,122,981,984 | Verified |
| Q4_K_M | 3,123,680,032 | Verified |

F16, FP8 and INT8 remained close to the reference. INT4 ConvRot Mixed
changed the framing. NVFP4, NVFP4 Mixed and Q4_K_M varied the angle of
the raised leg. F16 Mixed exceeded the source by 2,904 bytes and the
size guard blocked publication.

The [run record](../data/flux3-klein-t2i-render-validation-2026-12-11.json) preserves the workflow checksum,
render IDs, image checksums and file sizes. The approval covers the
diffusion checkpoint in this setup.
