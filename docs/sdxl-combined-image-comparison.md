# Joint SDXL text-encoder quantization image comparison

On 2026-12-07, three fixed-seed pairs were rendered using RealVisXL V50 Lightning
with both original text encoders versus both CLIP-L and bigG quantized as
original-key Q4_K_M GGUFs. The same checkpoint's diffusion model and baked VAE
remain unchanged. This follows the earlier independent CLIP-L and bigG checks
and closes the joint-encoder execution/comparison gap for this specific setup.

## Configuration

The original path uses the normal CheckpointLoaderSimple encoders. The combined
path uses the installed S2GGUFTextEncoderLoader with `type=stable_diffusion`,
`clip-l-Q4_K_M-2026-12-07.gguf` as its first encoder and
`clip-bigg-Q4_K_M-2026-12-07.gguf` as its second encoder. Both cases use:

- Seeds 55139240530686, 55139240530687 and 55139240530688.
- 20 steps, DPM++ 2M, Karras, CFG 2.6, 1024x1280, batch 1.
- The approved motel-doorway portrait prompt, an empty negative prompt and no LoRA.
- The same RealVisXL V50 Lightning checkpoint and its baked VAE.

Settings match the preceding isolated SDXL encoder probes. Text conditioning is
computed once per configuration and reused for its three seeds. Each seed uses
a fresh empty latent. Runs use direct installed-ComfyUI node execution on
Windows/RTX 5080 with PyTorch 2.9.1+cu130, not a full custom workflow or browser
replay. Sources and installed loader files are unchanged.

## Direct visual observations

All six complete images were inspected directly. The user subsequently accepted
the three displayed pairs, noting that the motif remains while execution varies.
The observations below are not an automated perceptual-quality score or general
acceptance of other models, prompts or precisions.

| Seed ending | Subject comparison | Other changes |
| --- | --- | --- |
| 30686 | Frontal full-body pose and black dress remain similar. Face/expression, hand/finger and garment details visibly change. | Motel framing, sign lettering and background details change. |
| 30687 | Glossy black dress, hand-on-hip pose and crossed legs remain. Face/expression and head/gaze direction visibly change. | Signage and background details differ. |
| 30688 | Face, dress, doorway framing and leg arrangement remain close, with small face/body/clothing-detail differences. | Sign lettering and other background differences are more noticeable. |

The core subject, scene and basic pose remain similar in all three pairs. No
obvious gross image collapse or gross anatomy regression was observed. The
first two pairs still show meaningful subject drift; they must not be described
as unchanged identity/expression or exact image equivalence. Background-only
differences do not independently count as material subject-quality warnings.

## Checks and artifacts

Both processes exited successfully. Assertions check finite positive/negative
conditioning, sampled latents and decoded pixels, expected image dimensions,
nonuniform output, and unchanged input size/mtime. Model/checkpoint SHA256 values
match the previous verified records. Prompt, seed list, sampler, steps, CFG,
resolution, checkpoint, VAE and LoRA status match between reports.

The combined load records the already documented optional CLIP-L warning
`clip missing: ['text_projection.weight']`. No other missing/unexpected weights
are reported. The whole-checkpoint reference loader does not emit that warning.

Local artifacts are in `I:\safetensors2GGUF\tests\sdxl-combined-2026-12-07`:

- `original-55139240530686.png` through `original-55139240530688.png`.
- `combined-55139240530686.png` through `combined-55139240530688.png`.
- `render_pairs.py`, `original.json`, `combined.json` and both logs.

`data/sdxl-combined-image-comparison-2026-12-07.json` preserves the reports,
qualitative observations and model/image/script/log checksums. No product code
changed and no full regression suite was rerun. Other prompts, checkpoints,
precision levels, LoRA, offload, complete custom workflows, browser/server,
clean-machine and non-Windows use remain outside this evidence. No memory-saving
claim is made for this companion route, which reconstructs full weights.
