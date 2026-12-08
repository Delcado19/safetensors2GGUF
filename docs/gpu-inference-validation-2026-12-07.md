# Scoped Windows inference validation, 2026-12-07

Eight complete images were produced through the installed ComfyUI Python and
native node implementations on an RTX 5080, using PyTorch 2.9.1+cu130.
Two additional image-conditioned Qwen3-VL encoder forwards passed. These checks
extend the historical CPU construction evidence to the specific inference paths
below; they do not qualify every checkpoint, precision, workflow or platform.

## Executed cases

| Component under test | Reference and changed run | Settings | Result |
| --- | --- | --- | --- |
| FLUX.3 Klein diffusion | Installed BF16 source; existing Q4_K_M with pinned Molbal b07c7e0 loader | Seed 20261015, 16 steps, CFG 1, Euler/Simple, 768x1024 | Both complete renders pass |
| Complete Huihui Qwen3-VL 4B text encoder | Original encoder; full original-key Q4_K_M through installed S2GGUF text loader, with native FLUX.3 diffusion unchanged | Same FLUX.3 settings | Complete render passes |
| SDXL CLIP-L | RealVisXL V50 Lightning checkpoint encoder; CLIP-L Q4_K_M through installed S2GGUF text loader | Seed 55139240530686, 20 steps, CFG 2.6, DPM++ 2M/Karras, 1024x1280, batch 1 | Reference and changed render pass |
| SDXL bigG | Same checkpoint; bigG Q4_K_M through installed S2GGUF text loader | Same SDXL settings | Changed render passes |
| ERNIE diffusion | BigLoveEryn1 BF16; original-key Q4_K_M through installed S2GGUF diffusion loader | Seed 20261015, 9 steps, CFG 1, Euler/Simple, 768x1024 | Both complete renders pass |

All runs use the repository's approved motel-doorway comparison prompt and no
LoRA. Each pair keeps its seed, sampling settings and other model components
fixed. The two SDXL comparisons share one native reference. To exercise the
public two-encoder companion node while changing one encoder at a time, the
other encoder uses an F32 GGUF container whose reconstructed tensors were
compared exactly with the extracted source. The extraction retains 196 CLIP-L
and 518 bigG tensors. The SDXL sampling settings/resolution/seed come from the
installed Jibs Basic SDXL V18 workflow, with a single-image batch and the tested
RealVisXL checkpoint. This is not a replay of that complete workflow.

The ERNIE case is a minimal native KSampler inference probe. It does not execute
the installed Jib ERNIE workflow's PAG, DualCFG, custom/lying sigmas, upscaling or
postprocessing, and does not qualify their behavior. Both ERNIE runs explicitly
select supported BF16 diffusion weights.

## Full VL image path

The recreated Qwen3-VL Q4_K_M retains all 713 tensors, including 315 vision and
18 DeepStack tensors. Original and GGUF encoders process the same 192x256 image
and text through the installed Flux3 tokenizer/model wrapper. Forward hooks
confirm execution of the vision tower and all three DeepStack merger modules.
Both return finite conditioning of shape `[1, 127, 20480]`; flattened cosine
similarity is 0.9998572468757629. This metric is not a semantic-quality score.
Caption generation and image-conditioned diffusion quality remain untested.

## Visual observations

The individual images were inspected directly. Within these pairs:

- FLUX.3 diffusion Q4_K_M changes face/expression and dress shape visibly.
- Qwen3-VL Q4_K_M changes arm placement: one hand is raised against the doorway.
- CLIP-L Q4_K_M keeps the main subject close; background/signage changes alone
  are not treated as a material subject-quality warning.
- bigG Q4_K_M visibly changes face/expression, pose and clothing details.
- ERNIE Q4_K_M visibly changes gaze/expression and head angle.

No gross image collapse was observed in these pairs. They do not establish
quality equality, a precision recommendation, or behavior across other seeds.
Numerical image differences in the JSON are not quality scores.

## Assertions, warnings and corrections

The render probes check finite text conditioning, sampled latents and decoded
pixels, expected image dimensions, nonuniform output, and unchanged input file
size/mtime. Relevant missing/unexpected-weight warnings fail the probes. The
separate SDXL companion loads retain the already documented optional CLIP-L
warning `clip missing: ['text_projection.weight']`; it is recorded explicitly.
No other missing/unexpected weights were reported by these render probes.

The first successful native VL forward logged an ignored
`ModelPatcher.__del__` callback error at Python interpreter shutdown. The probe
had retained its loader in a global variable. Explicit disposal while ComfyUI
modules are alive gives clean repeated original and GGUF runs. Production
ComfyUI was not patched. A local Path/module variable collision initially
stopped CLIP preparation before extraction; renaming the path variable resolved
it. The failed and corrected logs remain on I:. The first report aggregation
used project Python without Pillow and stopped before writing; aggregation uses
the already installed ComfyUI Python instead, with no package installation.

## Evidence and limits

`data/gpu-inference-validation-2026-12-07.json` records per-run results, model,
source-code, script, log and image SHA256 values, historical model checksum
comparisons, and the pixel/embedding comparisons. Complete local artifacts are
under `I:\safetensors2GGUF\tests\render-validation-2026-12-07`; newly generated
GGUFs are under `I:\safetensors2GGUF\conversions`. The standalone scripts retain
the assertions used for these tests. The installed companion source files match
the repository files by SHA256. Installed weights, loader files and user
workflows were not modified.

No full pytest, lint or frontend build was rerun: product code is unchanged.
Browser/server execution, clean-machine installation, Linux/macOS, additional
checkpoints/precisions/seeds, LoRA, forced offload, and broad performance or
RAM/VRAM claims remain outside this evidence. Companion loaders still reconstruct
full CPU weights and do not implement low-bit inference kernels.

Windows System event 1074 at 16:48:48 local time identifies winlogon.exe/SYSTEM
as initiating an orderly shutdown with reason 0x500ff; it does not identify the
underlying trigger. This validation session issued no shutdown command.
