# Qwen3-VL-4B / FLUX.3 Klein T2I render validation

The user approved all nine rendered conversions of
`qwen3vl-4b-abliterated.safetensors`. The
[diffusion comparison](flux3-klein-t2i-render-validation-2026-12-11.md)
supplied the T2I workflow, seed and fixed FLUX.3 Klein BF16 checkpoint.
The BF16 encoder reference reproduced the previous reference pixel for pixel.
Q4_K_M used `S2GGUFTextEncoderLoader` with CLIP type `flux3`.

| Format | Bytes | Workbench result |
| --- | ---: | --- |
| BF16 | 8,875,713,408 | Reference |
| F16 | 8,875,718,832 | Verified |
| F16_MIXED | 8,875,719,184 planned | Larger than source |
| FP8 | 4,831,446,608 | Verified |
| FP8_MIXED | 4,831,446,608 | Verified |
| INT8 | 4,836,864,368 | Verified |
| INT8_MIXED | 4,836,864,368 | Verified |
| INT4_CONVROT_MIXED | 2,814,686,472 | Verified |
| NVFP4 | 3,062,083,824 | Verified |
| NVFP4_MIXED | 3,062,083,824 | Verified |
| Q4_K_M | 4,113,807,072 | Verified |

F16 Mixed exceeded the source by 5,776 bytes and the size guard blocked
publication. The remaining variants preserved the scene. The most visible
changes in the contact sheet were framing and leg position in INT4 ConvRot Mixed.

All published exports retained 315 vision tensors, including 18 DeepStack
tensors. The GGUF uses K-quants for 104 vision matrices, including six DeepStack
projections. This run exercised T2I text conditioning. Vision and DeepStack
coverage comes from file inspection.

The [run record](../data/flux3-qwen3-vl-4b-render-validation-2026-12-12.json) preserves workflow settings, file sizes,
render IDs and PNG checksums. Scratch image paths are historical.
