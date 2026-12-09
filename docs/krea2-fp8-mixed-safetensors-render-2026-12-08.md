# Krea 2 FP8_MIXED Safetensors test

I: artifact paths below are historical; the user requested cleanup of the
remaining Krea-specific models and test artifacts after this documentation is
pushed.

Date: 2026-12-08. This is a one-seed conversion, load and render check of the
installed Krea 2 RAW BF16 diffusion model. It is not a family-wide quality or
runtime-memory qualification.

## Conversion

Source: `G:\ComfyUI-Easy-Install\ComfyUI\models\diffusion_models\Krea 2 - Base\krea2_raw_bf16.safetensors`
(26,283,332,608 bytes). The generic Safetensors writer detected architecture
`krea2` and exported `FP8_MIXED` to
`I:\safetensors2GGUF\conversions\krea2_raw_bf16_fp8_mixed_2026-12-08.safetensors`
(14,128,290,288 bytes, 654 tensors). This is 46.3% smaller on disk. The writer's
output-size guard prevented publication above source size. The installed source
was not modified. The FP8 layer metadata sets
`full_precision_matrix_mult: true`.

## Runtime comparison

The output was copied into the isolated Krea test profile and loaded with
ComfyUI 0.45.0's native `UNETLoader` (`weight_dtype=default`), not the Molbal
GGUF loader. The existing BF16 reference was reused; no BF16 render was made
for this test. Both variants use the user's `Krea 2 - Testing WF.json` setup:
1024x1024, seed `684225190733`, 25 steps, CFG 3.5, Euler/Beta, AuraFlow shift
4/flow, denoise 1, same prompt/negative prompt, Huihui-Qwen3-4B-VL and WAN 2.1
VAE. FP8_MIXED completed in 96.31 seconds.

Both images retain the motel-at-night scene, neon, full-body adult woman and
short reflective black dress. FP8_MIXED changes the pose (both arms raised)
and doorway framing versus BF16, without gross image collapse. This is one
seed; judge only this displayed pair, not every prompt/checkpoint. The file is
confirmed smaller on disk; comparative inference VRAM was not measured.

| Variant | Image | Prompt ID |
| --- | --- | --- |
| Existing BF16 reference | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_BF16__seed_684225190733_00001_.png` | `b787f1ab-fab1-4fde-a1f1-e60e7de9b440` |
| FP8_MIXED Safetensors | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_FP8_MIXED__seed_684225190733_00001_.png` | `b7e7a68b-7b78-44cf-8b40-3474da120a6d` |

The conversion output, isolated-profile copy, run script and API record were
stored under `I:\safetensors2GGUF` at run time. Cleanup follows the documentation
push; the isolated server is shut down.

## Artifact cleanup

Comparison PNGs were removed on 2026-12-08 at the user's request; only the BF16 reference PNG was retained. The settings, prompt IDs, hashes and visual findings above remain the run record.
