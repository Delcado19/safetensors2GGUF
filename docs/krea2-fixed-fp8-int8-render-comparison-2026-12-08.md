# Krea 2 RAW fixed FP8 and INT8 comparison

I: paths below are historical run locations. The user requested that remaining
Krea-specific test folders and conversion outputs be removed after this
documentation is pushed.

Date: 2026-12-08. The BF16 source was converted to native ComfyUI Safetensors
FP8 and INT8 after protecting `last.modulation.lin` from scaled quantization.
Both outputs were accepted by the isolated native `UNETLoader` and rendered
with the same seed and generation settings as the saved Krea 2 Testing WF.

The source is `krea2_raw_bf16.safetensors`, SHA-256
`f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7`.
`last.modulation.lin` is F16 with shape `[2, 6144]` in both converted files;
neither output has scale metadata for that direct Parameter.

| Variant | Bytes | SHA-256 | Render time | Image |
| --- | ---: | --- | ---: | --- |
| BF16 reference | 26,283,332,608 | source hash above | 72.26 s (recorded prior run) | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_BF16__seed_684225190733_00001_.png` |
| FP8 fixed | 12,825,025,656 | `2acd53cb6ef5e95ba5d85eedeb01d5fcbb76ce1542d790c3cf0338d67c3fc72d` | 92.30 s | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_FP8_FIXED__seed_684225190733_00001_.png` |
| INT8 fixed | 12,832,507,360 | `7dd7a0671710cb0e19039e57c10e87639aae354afa21864448c1d9a1e6fb92d3` | 60.14 s | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_INT8_FIXED__seed_684225190733_00001_.png` |

All three use seed `684225190733`, 1024x1024, 25 steps, CFG 3.5, Euler,
Beta scheduler, AuraFlow shift 4/flow, denoise 1, prompt
`A gorgeous adult woman leaning against a motel doorway at night, full body,
both hands visible, wearing a short black dress made of reflective rubber and
heels, neon sign glowing behind her, wet pavement reflections, smoky cinematic
atmosphere, sultry expression, dark noir sensuality, realistic skin, premium
cover art, masterpiece.`, negative prompt `blurry, bad anatomy, slender`,
Huihui-Qwen3-4B-VL (`krea2`) and the WAN 2.1 VAE.

The isolated ComfyUI process had custom nodes disabled. Runs used the existing
API graph that reproduces these settings, with `EmptySD3LatentImage` and
`SaveImage` in place of the workflow's `PixaromaResolution` and
`SaveImageClean`; these substitutions affect latent creation/output handling,
not the recorded sampler or conditioning settings. This is not a literal
execution of the saved UI graph.

Visual inspection: FP8 closely preserves the BF16 pose and framing; small face,
body and background differences remain. INT8 changes pose and composition more
clearly, with both arms extended, while retaining the motel, full-body subject
and reflective black dress. Neither image has the previous plain-FP8/INT8
collapse. This is one seed and one RAW checkpoint; it does not establish a
general fidelity threshold or VRAM reduction. No second BF16 render was made.

Immutable run details are in
`data/krea2-fixed-fp8-int8-render-comparison-2026-12-08.json`; per-run API
records and image copies were stored under `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08`
at run time; cleanup follows the documentation push.

## Artifact cleanup

Comparison PNGs were removed on 2026-12-08 at the user's request; only the BF16 reference PNG was retained. The settings, prompt IDs, hashes and visual findings above remain the run record.
