# Joint ERNIE quantization: three matched-seed image comparisons

On 2026-12-07, six complete images were rendered through the installed ComfyUI
Python on an RTX 5080. This check compares the combined quantized diffusion and
text encoder against the fully unquantized reference, following the user's
priority of image fidelity. Neither source model nor installed loader code was
changed.

## Compared configurations

| Component | Original reference | Combined quantized case |
| --- | --- | --- |
| Diffusion | BigLoveEryn1 BF16 Safetensors, normal UNETLoader | Original-key ERNIE Q4_K_M GGUF, installed S2GGUFDiffusionLoader |
| Text encoder | Repaired ponpoke Ministral-3-3B BF16 Safetensors | The same source converted to native INT8_MIXED Safetensors |
| Text loader | Normal CLIPLoader, type flux2 | Normal CLIPLoader, type flux2 |
| VAE | Installed Flux2 VAE | Same file |

Both cases use seeds **20261015, 20261016 and 20261017**, 9 steps, Euler/Simple,
CFG 1, 768x1024, batch 1, and no LoRA. Text conditioning is computed once per
configuration and reused for its three seeds. Diffusion weights are loaded once
per configuration; each seed receives a fresh empty latent. This is direct node
execution, not a replay of the full custom user workflow or a browser test.

The positive prompt is unchanged:

> A gorgeous adult woman leaning against a motel doorway at night, full body,
> both hands visible, wearing a short black dress and heels, neon sign glowing
> behind her, wet pavement reflections, smoky cinematic atmosphere, sultry
> expression, dark noir sensuality, realistic skin, premium cover art, masterpiece.

The negative conditioning uses the same native ConditioningZeroOut node in both
cases.

## Observed image fidelity

All six complete images were inspected directly. The user subsequently accepted
the differences in these three displayed pairs. These qualitative observations
are not an automated perceptual-quality score or general acceptance of other
models, prompts or precisions.

| Seed | Subject comparison | Other visible changes |
| --- | --- | --- |
| 20261015 | Dress, doorway framing and bent-leg stance remain close. Head angle, eyelids and downward gaze visibly change the expression. | Sign lettering, smoke and background details change. |
| 20261016 | Frontal composition, black dress and crossed-leg stance remain. Facial appearance/expression and gaze change visibly. | Shoe/ankle-strap and sign/background details differ. |
| 20261017 | Face/gaze, leaning posture, dress and leg arrangement remain close, with small face/body-contour differences. | Sign, door and background details change. |

The scene and core subject/pose remain similar across all three pairs. No
obvious gross image collapse or gross anatomy regression was observed. The two
expression changes are meaningful subject drift; the result must not be
described as unchanged faces/expressions or image equivalence. Background-only
changes are not independently treated as a material subject-quality warning.

## Behavioral checks and artifacts

Both processes exited successfully. Assertions check finite conditioning,
latents and pixels, exact output dimensions, nonuniform images, unchanged model
file size/mtime, and no missing/unexpected-weight warnings. Reference and
combined reports have matching prompts, seeds, sampling settings, VAE and LoRA
status. Image hashes and source/output model checksums are recorded in
`data/ernie-combined-image-comparison-2026-12-07.json`.

Files are under `I:\safetensors2GGUF\tests\ernie-combined-2026-12-07`:

- `original-20261015.png`, `original-20261016.png`, `original-20261017.png`
- `combined-20261015.png`, `combined-20261016.png`, `combined-20261017.png`
- `render_pairs.py`, `original.json`, `combined.json` and their logs

No product code changed and no full regression suite was rerun. This test does
not qualify other prompts/scene families, checkpoints, precisions, LoRA,
offload, the complete custom user workflow, server/UI execution or other
platforms. It also makes no combined-route RAM/VRAM claim: the original-key
diffusion companion still reconstructs complete floating-point weights.
