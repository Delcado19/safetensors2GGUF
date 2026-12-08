# Qwen3-VL image-reference auto-prompt comparison

On 2026-12-07, original full Qwen3-VL-4B and its full original-key Q4_K_M
each described the same three reference images through native TextGenerateV2.
Hooks confirmed the vision tower and all three DeepStack mergers executed.
The unchanged descriptions now each produce a complete downstream image.

## Scope and settings

Only the image-caption VL encoder changes. Both sets of captions feed the same
original FLUX.3 text encoder, original BF16 diffusion model, Flux2 VAE and
ReferenceMultiLatent reference images. This isolates an image-grounded auto-prompt
path; it does not qualify every quantized VL hidden-state conditioning role.

The caption instruction comes from the installed Krea 2 inpaint workflow.
Generation is greedy without MTP, at a 512-pixel vision long edge. Original
caption lengths are 63, 64 and 59 words; Q4 lengths are 59, 58 and 55 words.
The requested 60-90 words is therefore missed in four cases. Captions were not
rewritten or padded. OCR accuracy is not qualified. The complete captions,
instruction and vision execution evidence are retained in
`data/qwen-vl-image-reference-caption-validation-2026-12-07.json`.

Downstream rendering uses seeds 20261015, 20261016 and 20261017, 16 Euler/Simple
steps, CFG 1, no LoRA, and a 1024-pixel long edge. Cases 0/2 are 768x1024;
case 1 is 816x1024. The same source image also supplies VAE reference latents
in each pair, which strongly constrains the result.

## Results

All six images were inspected directly. Cases 0 and 2 retain a very close
subject, face, dress, pose and framing, with small detail changes. Case 1 retains
the subject motif, glossy dress, hand-on-hip pose and scene, but visibly changes
head/face, garment, body placement, shoes and framing. No obvious gross image
collapse was observed. None of the pairs is pixel-identical.

Mean absolute decoded RGB differences on a 0-255 scale are 0.3011, 31.4875 and
0.2623 respectively. These are difference measurements, not perceptual-quality
scores or evidence of general identity preservation. The user accepted these
three displayed pairs in the subsequent conversation; broader acceptance is not
implied.

Both fresh processes exited successfully with finite conditioning, latents and
pixels, expected dimensions, nonuniform output, unchanged source size/mtime and
no captured warnings. Pair settings/reference hashes match and image hashes were
checked. Original-caption rendering took 48.990 s; Q4-caption rendering took
42.705 s. Caption generation is excluded and both renders use original downstream
models, so these timings are not a quantized-inference speed comparison.

The earlier original run stalled while the game was running and was stopped.
After the user ended the game, pre-run GPU usage was 1478 MiB / 16303 MiB at 1%
utilization. The original resolution then completed without changes to sampling
or models. This supports resource contention as an explanation but does not
conclusively establish the earlier cause. Its aborted report remains preserved.

## Artifacts and limits

`I:\safetensors2GGUF\tests\qwen-vl-reference-2026-12-07` contains
`original-retry-0.png` through `original-retry-2.png`, the matching
`q4km-retry-*.png`, `render_reference_prompts_retry.py`, both
`*-renders-retry.json` reports and both `*-retry.log` files.
`data/qwen-vl-reference-image-comparison-2026-12-07.json` preserves reports,
observations, pair checks and artifact checksums.

No product code, installed files or source models changed. No full regression
suite was rerun. Other motifs, broader reference images, LoRA, offload and other
precisions remain untested. This companion Q4 loader reconstructs full weights;
this comparison makes no VRAM-saving claim.
