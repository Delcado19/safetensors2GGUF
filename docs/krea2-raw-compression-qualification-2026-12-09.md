# Krea 2 RAW compression qualification

Date: 2026-12-09. This records the completed storage and motif review for the
installed Krea 2 RAW BF16 checkpoint. The user's criterion is smaller converted
model files and a stable, accepted motif; VRAM use is outside this qualification.

## File sizes

Source: `krea2_raw_bf16.safetensors`, 26,283,332,608 bytes. Every listed
conversion is smaller than that source.

| Format | Container | Converted bytes | User's decision |
| --- | --- | ---: | --- |
| Q4_0 | GGUF | 8,316,720,160 | Preferred GGUF sweet spot; motif approved |
| Q5_1 | GGUF | 10,660,189,216 | Additional render approved |
| NVFP4 | Safetensors | 7,217,122,456 | Stable motif; approved |
| NVFP4_MIXED | Safetensors | 8,810,461,264 | Stable motif; approved |
| Q8_0 | GGUF | 14,565,970,976 | Exploratory only; not needed for the selected route |

The Workbench RAW row also records the reviewed Testing WF renders in FP8,
FP8 Mixed and INT8 Mixed as Verified. The plain INT8 comparison showed visible
pose and framing drift. See the [plain FP8/INT8 comparison](krea2-fixed-fp8-int8-render-comparison-2026-12-08.md)
and [FP8 Mixed comparison](krea2-fp8-mixed-safetensors-render-2026-12-08.md)
for the initial batch. Q5_0 and Q8_0 are outside the representative GGUF result.

## Render evidence

- **Q4_0:** rendered through the pinned Molbal `UnetLoaderGGUF`; user approved
  motif preservation and selected it as the GGUF sweet spot. The recorded pair
  used seed `684225190733`, 1024x1024, 25 steps, CFG 3.5, Euler/Beta and the
  2026-12-08 Testing WF settings. The subject and scene remain; face, pose and
  framing vary. This is a separate workflow revision from the 2026-12-09
  768x1344 `er_sde` runs below. See [the matched Q4 comparison](krea2-raw-test-workflow-bf16-q4_0-comparison-2026-12-08.md).
- **Q5_1:** rendered through the pinned Molbal `UnetLoaderGGUF` and approved.
  The saved workflow SHA-256 is
  `9dfa6781c51d77c6359eb3dfcd0459275cd4e52bf6c58905a47c2eaa629ddb72`; seed
  `5708343898117045`, 768x1344, 25 steps, CFG 3.5, `er_sde`/Beta, AuraFlow
  shift 4/flow. The Molbal log identified 256 Q5_1 and 174 F32 tensors. In the
  isolated profile, Pixaroma's latent, seed and output helpers were replayed
  with ComfyUI core nodes using the saved workflow's values.
- **NVFP4 and NVFP4_MIXED:** both rendered with the same saved workflow and
  seed as Q5_1. The user described the motifs as very stable and approved them.

The saved comparison record includes the BF16 reference and image hashes for
the three 2026-12-09 renders. Per the user's instruction, model outputs, PNGs,
isolated profiles and run logs on I: were cleaned after the comparison. The source checkpoint and user workflow on G: are preserved.

The approved results are scoped to this RAW checkpoint, workflow and seed.
They do not qualify other Krea checkpoints or seeds. Stock city96 cannot load
Krea GGUF; use the pinned Molbal loader. No VRAM measurement or claim is made.
