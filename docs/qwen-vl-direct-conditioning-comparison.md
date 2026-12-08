# Direct Qwen3-VL image conditioning: original versus Q4_K_M

On 2026-12-08, three reference images each produced an original-encoder and a
full-Q4_K_M-encoder render through the installed Krea 2 reference-conditioning
path. No generated caption is used. This follows the separately accepted
auto-prompt comparison and tests a different use of the same full VL encoder.

## Configuration

The installed `AusBossKrea2Encode.encode` node runs with `vlm_reference=True`.
It tokenizes the reference image and prompt, computes vision-conditioned hidden
states and attaches VAE reference latents. Native CLIPLoader loads the original
Huihui Qwen3-VL-4B with type `krea2`; S2GGUFTextEncoderLoader loads the existing
full original-key Q4_K_M with the same type. The entire encoder changes, not just
its vision tower.

Both configurations use the installed `bf95Krea2DarkRealism_v4.safetensors`,
`Krea2-HD-vae.safetensors`, 8 er_sde/simple steps, CFG 1, denoise 1 and no LoRA.
Model/VAE/sampling choices follow the installed Krea 2 inpaint workflow.
This reduced direct-node test omits its AnyPaint LoRA, model patch, mask, crop
and stitch stages; it is not a full masked-inpaint workflow replay.

The fixed diffusion file is already stored with FP8/packed data and is identical
in both cases. It is not an unquantized diffusion reference or a diffusion
quantization comparison. Only the original versus Q4 VL encoder is compared.

The same three source PNGs as the auto-prompt test are used, with reference
long edge 384 and output long edge 1024 (768x1024, 816x1024, 768x1024).
Seeds are 20261015, 20261016 and 20261017. Both variants use this exact prompt:

> A gorgeous adult woman leaning against a motel doorway at night, full body,
> both hands visible, wearing a short black dress made of reflective rubber and
> heels, neon sign glowing behind her, wet pavement reflections, smoky cinematic
> atmosphere, sultry expression, dark noir sensuality, realistic skin, premium
> cover art, masterpiece.

The negative prompt is empty. Sampling starts from empty latents; the reference
is supplied through VL conditioning and the node's reference latents, not a
partially denoised source latent.

## Execution evidence

All six renders completed. Hooks verify the vision tower and all three DeepStack
mergers execute on each image. A pre-forward hook on the language transformer
also verifies three DeepStack feature tensors and a nonempty visual-position
mask are actually supplied. Positive conditioning shapes are [1,184,30720],
[1,196,30720] and [1,184,30720]. A separate diffusion text-fusion hook confirms
that conditioning reaches the image model during sampling.

Both processes pass finite-conditioning/latent/pixel, output-dimension,
nonuniform-image and unchanged-input-size/mtime checks without captured warnings.
Image/reference hashes and paired settings match. Source/output model SHA256s
were measured after rendering and recorded with node/workflow/script hashes.
The full Q4 encoder hash still matches the previous recorded artifact.

## Visual and numerical observations

All six complete images were inspected directly. In every pair the motif,
reflective black dress and basic pose remain recognizable. Case 0 changes
leg/heel placement, dress/body outline and face details. Case 1 changes face/head,
crossed-leg arrangement and framing. Case 2 changes face/head, dress folds, legs
and framing. No obvious gross image collapse was observed. The user subsequently
accepted these three displayed pairs; there is no general image/identity equality
claim.

None is pixel-identical. Mean absolute RGB differences on a 0-255 scale are
18.2460, 31.9719 and 22.1101. Flattened conditioning cosines are 0.97177,
0.98594 and 0.21805: the third is substantially lower. These are measurements,
not perceptual scores; no cause for the third conditioning discrepancy is
established by this test, and it must not be described as uniformly close
numerical conditioning.

## Artifacts and limits

`I:\safetensors2GGUF\tests\qwen-vl-direct-2026-12-08` contains
`original-0.png` through `original-2.png`, matching `q4km-*.png`, saved positive
conditioning tensors, `render_direct.py`, both JSON reports and complete logs.
`data/qwen-vl-direct-conditioning-comparison-2026-12-08.json` preserves reports,
checks, observations, source precision counts and checksums.

No installed/product code or source model changed, and no full regression suite
was rerun. Other motifs, full masked editing, LoRA, offload and other models or
precisions remain untested. The companion loader reconstructs floating-point
weights; this test makes no inference-memory-saving claim.
