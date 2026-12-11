# Qwen Image 2.1 and Qwen3-VL-8B render comparison

The Workbench entries **Qwen Image 2.1** and **Qwen3-VL-8B / Qwen Image 2.1**
use the reviewed 2026-12-11 comparison. The source pair was
`NoctQ_V4_bf16.safetensors` and
`Qwen-Image-2.1-Text-Encoder-Heretic[pottokao].safetensors`. The user approved
every rendered diffusion variant and every rendered encoder variant except
INT4 ConvRot Mixed, which showed visible outfit and framing changes.

The saved `Qwen Image 21 - T2I-Wildcards-Qwen3.5.json` used 768 × 1152, seed
842487764612493, 25 Euler/simple steps and CFG 1. The wildcard seed was
611451060149304 and the prompt enhancer used its saved passthrough setting.
Both sets used the texture-fix Qwen Image 2.1 BF16 VAE and the same reference
image. The diffusion set fixed the BF16 encoder. The encoder set fixed the
BF16 diffusion checkpoint. ComfyUI 0.45.0 produced 19 successful render jobs
and 20 verified PNGs, including the shared reference in each folder.

| Format | Diffusion bytes | Diffusion result | Encoder bytes | Encoder result |
| --- | ---: | --- | ---: | --- |
| BF16 | 14,230,280,896 | Reference | 17,534,334,584 | Reference |
| F16 | 14,230,282,744 | Verified | 17,534,340,280 | Verified |
| F16 Mixed | 14,230,282,816 planned | Larger than source | 17,534,340,656 planned | Larger than source |
| FP8 | 7,115,242,736 | Verified | 10,017,157,624 | Verified |
| FP8 Mixed | 7,251,007,152 | Verified | 10,017,157,624 | Verified |
| INT8 | 7,121,159,196 | Verified | 10,022,897,832 | Verified |
| INT8 Mixed | 7,256,775,888 | Verified | 10,022,897,832 | Verified |
| INT4 ConvRot Mixed | 3,767,115,392 | Verified | 6,880,847,568 | Visual drift |
| NVFP4 | 4,002,798,564 | Verified after shape fix | 6,728,583,928 | Verified |
| NVFP4 Mixed | 4,197,577,616 | Verified | 6,728,583,928 | Verified |
| GGUF Q4_K_M | 4,474,343,584 | Verified with Molbal | 10,324,986,464 | Verified with S2GGUF |

F16 was published as an explicit float cast. The size guard rejected both
F16 Mixed outputs. BF16 and F16 both store 16 bits per element. The planned
F16 Mixed tensor payload matches the source byte count for each checkpoint.
The safetensors headers account for the entire increase of 1,920 bytes for
diffusion and 6,072 bytes for the encoder compared with BF16.

The original plain diffusion NVFP4 export failed at
sampling because ComfyUI inferred width 32 from the packed image-input weight.
The approved NVFP4 export stores `img_in.weight` at width 64 through the
[NVFP4-specific guard](issues_analysis.md).

Diffusion GGUF used the pinned Molbal snapshot
`b77b9d8124656aa1a548d95c617da4d16cab1a2e` and its `UnetLoaderGGUF`.
Encoder GGUF used `S2GGUFTextEncoderLoader`. Each encoder export retained all
351 vision tensors, including 18 DeepStack tensors. The render exercises the
text-to-image conditioning path. File sizes describe storage on disk.
The [run record](../data/qwen-image21-render-validation-2026-12-11.json)
keeps settings, file hashes, render IDs and PNG checksums.
