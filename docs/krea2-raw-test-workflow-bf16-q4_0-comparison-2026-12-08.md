# Krea 2 RAW with the user's Testing WF

The I: paths below are historical run locations. The user requested removal of
the remaining Krea-specific test directory and conversion outputs after this
documentation is pushed.

Date: 2026-12-08. This is the corrected same-seed BF16/Q4_0 pair, using the
user's `Krea 2 - Testing WF.json`. It supersedes the earlier simplified-workflow
pair for image-quality assessment; that first pair had severe shared artifacts.

Both runs used 1024x1024, seed `684225190733`, 25 steps, CFG 3.5, Euler sampler,
Beta scheduler, AuraFlow shift 4/flow, denoise 1, the workflow's negative prompt
`blurry, bad anatomy, slender`, Huihui-Qwen3-4B-VL (`krea2`) and the workflow's
WAN 2.1 VAE. Positive prompt matches the saved workflow. Source loaded with
native `UNETLoader`; quantized model used the pinned Molbal GGUF loader.

BF16 completed in 72.26 seconds; Q4_0 in 104.29 seconds. Both completed on the
isolated ComfyUI server with the Molbal loader available; only the GGUF case used
that loader. The output shows the requested motel doorway, neon, reflective
black dress and full-body woman in both cases. Face, pose and framing differ
visibly, with no gross image collapse in this single pair. This is one seed and
does not establish general quality or runtime-memory improvement.

| Variant | Image | Prompt ID |
| --- | --- | --- |
| BF16 original | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_BF16__seed_684225190733_00001_.png` | `b787f1ab-fab1-4fde-a1f1-e60e7de9b440` |
| Molbal Q4_0 | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_Q4_0__seed_684225190733_00001_.png` | `e2b086c5-3a98-4b62-aa63-796a51d5e1c1` |
| Molbal Q5_0 | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_Q5_0__seed_684225190733_00001_.png` | `592ac8a8-a080-4506-a1df-bfbbc2612653` |
| Molbal Q8_0 | `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_TestWF_Q8_0__seed_684225190733_00001_.png` | `413c2129-6ba3-49e9-9448-a6272b2396ed` |

Q5_0 and Q8_0 used the same graph and fixed seed; only their diffusion model
file changed. Their render times were 116.36s and 72.22s. A second BF16 image
was not generated for these runs; the existing BF16 reference was reused.
Visual review: the motel, full-body subject and reflective black dress remain
present at Q4_0, Q5_0 and Q8_0. Pose and framing vary against BF16 at all three
tested levels; this single seed does not locate a general threshold or prove
that Q8_0 always matches BF16. The conceptual motif is preserved in these
images, while exact composition is not. Q8_0 GGUF is 14,565,970,976 bytes.

Run scripts, API records, logs and images were stored in the same test folder at
run time; cleanup follows the documentation push. The original source model and
user workflow on G: remain intact.

## Artifact cleanup

Comparison PNGs were removed on 2026-12-08 at the user's request; only the BF16 reference PNG was retained. The settings, prompt IDs, hashes and visual findings above remain the run record.
