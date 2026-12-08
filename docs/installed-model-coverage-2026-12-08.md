# Installed-model coverage and implementation backlog

## Binding scope

The installed inventory is the mandatory baseline for locally runnable image/video
generation models and their associated text encoders, with matching output loaders.
The latest user decision excludes standalone CLIP-Vision, ControlNet/model patches,
PuLID, detection, segmentation, RIFE frame interpolation, embeddings, audio and
standalone LLM/projector roles. Integrated vision components in associated VL text
encoders remain included; excluding standalone CLIP-Vision does not authorize
stripping those components. The historical matrix below predates this narrowing.
Defer LoRAs and upscalers, including SEEDVR2. Applying an ordinary LoRA to a
quantized base does not establish a quantized-LoRA loader contract.

Subsequent user decision on 2026-12-08: exclude VAE conversion/quantization,
including preview decoders, because the potential savings do not justify it.
Existing workflow VAEs remain unchanged. This removes eight VAE and five preview
decoder files from the original 82 candidates, leaving 69. The census, matrix
and counts below preserve the original audit snapshot; their VAE entries are
excluded from the current implementation backlog.

Target consumer gaming GPUs: 16 GB is the main planning tier, with 24/32 GB tiers.
RAM offload is explicitly allowed. These tiers are planning targets, not runtime
qualification. Do not exclude models
solely because their unquantized files exceed VRAM. Hardware feasibility remains
unqualified until tested. No model is silently excluded on that basis here.

## Evidence and limits

The six files in `G:\ComfyUI-Easy-Install\comfyui_scan` were read in full and
cross-checked against `G:\ComfyUI-Easy-Install\ComfyUI\models`.
The scan and live core identify commit
`c5751c81abe131202eea9e4c66d000589013dd0b`.

All 225 scan model-file entries matched live files, with no missing/new entries
or header inspection errors. These are files, not 225 distinct architectures.
The full directory walk contained 2,095 files, including previews and metadata;
two incomplete download files are recorded separately and are not installed models.
The scan's single leading parent component was normalized against the explicitly
supplied model root. No source was moved or modified.

| Disposition | Files |
| --- | ---: |
| Current candidates | 82 |
| Deferred LoRAs | 114 |
| Deferred upscalers | 14 |
| Inactive quarantine | 15 |
| Total scan entries | 225 |

All 64 candidate Safetensors headers and six GGUF headers were inspected without
loading weights. The remaining 12 candidate PT/PTH/ONNX files were inventoried
without deserializing pickle checkpoints. Source-loader evidence comes from
installed code, not successful runtime node registration or model execution.
All 225 file sizes and modification times still matched the census when the
classification completed. Historical render acceptance remains limited to its
recorded checkpoint, workflow and installed runtime.

Machine-readable evidence:

- [Complete census](../data/installed-model-coverage-census-2026-12-08.json):
  scan hashes, file headers and custom-node inventory.
- [Support matrix JSON](../data/installed-model-support-matrix-2026-12-08.json):
  all 225 classifications, loader-source hashes/lines, notes and scope decisions.
- [Support matrix CSV](../data/installed-model-support-matrix-2026-12-08.csv):
  one row per scan entry for filtering and review.

## Confirmed gaps and required distinctions

| Candidate classification | Files | Meaning |
| --- | ---: | --- |
| Existing diffusion route | 21 | A converter route exists; not universal precision/runtime qualification. |
| Existing text route | 15 | A converter route exists; not universal full-VL or tokenizer qualification. |
| Diffusion component only | 8 | SDXL checkpoint conversion does not automatically include embedded CLIP/VAE. |
| Missing model-role route | 26 | Auxiliary roles need explicit application dispatch and output-loader qualification. |
| GGUF application input gap | 6 | Low-level tools do not establish an integrated Workbench GGUF input route. |
| Missing diffusion detection | 1 | Installed MOSS Image is not recognized. |
| Text-family classification gap | 1 | Installed hybrid Qwen3.5 is broadly classified as Qwen3-VL. |
| Shared architecture review | 1 | Anima maps to Cosmos; variant policy needs review. |
| Role contract review | 1 | SDXL ControlNet architecture detection does not prove a ControlNet output contract. |
| Source loader unconfirmed | 1 | PuLID remains on hold pending a matching loader. |
| Small-asset scope review | 1 | Textual-inversion embedding needs a useful supported output target. |

MOSS Image has `shared_block_modulation.weight` and
`layers.0.proj.ffn_up_gate.weight`; installed ComfyUI explicitly recognizes
MOSSImage, while converter detection returns unknown. Its Qwen3.5-9B encoder
contains hybrid `linear_attn` tensors and vision tensors without the older
DeepStack layout. Generic original-key preservation might be possible, but
does not validate the current Qwen3-VL family classification or precision policy.

The 26 missing role routes cover standalone VAEs, preview decoders, CLIP-Vision,
model patches, MediaPipe, RIFE frame interpolation, RMBG, SAM/SAM3 and YOLO.
These auxiliary roles are now outside the narrowed scope. Several source loaders are present;
that does not mean they accept GGUF or native low-bit Safetensors. Float narrowing
may be appropriate for some roles, but is not yet a qualified conversion here.

Installed city96 GGUF image architecture allowlists omit `flux3`, `krea2`,
`qwen_image21` and `moss_image`. Existing project-pinned Molbal or companion
routes must be evaluated separately. Original-key companion files are not
standard Molbal files; their loaders reconstruct floating weights and do not
establish low-bit inference VRAM savings.

The three installed Qwen3.5 LLM/projector GGUF files have an installed structured
VL loader source, but exact Qwen3.5 compatibility was not executed. The three
installed Wan/Z-Image diffusion GGUFs also lack an integrated application input
route. Existing files or filenames do not prove source/output parity.

## Implementation order

1. Add explicit MOSS diffusion and hybrid Qwen3.5 encoder contracts together,
   preserving complete vision and hybrid-attention state. Establish an actual
   output-loader path before conversion and resource/quality qualification.
2. Resolve Anima variant policy and make checkpoint diffusion/text-encoder
   component handling explicit, leaving VAEs untouched. Auxiliary role dispatch
   is outside the current scope.
3. Qualify installed Wan video models through complete conversion and local
   loading/rendering, rather than treating schematic 5D tensor tests as video
   inference proof. Broader local video families remain in scope when matching
   loaders and feasible hardware are identified.
4. Integrate GGUF input/requantization for generation models and their associated
   text encoders. Standalone LLM/projector and auxiliary-model work is excluded.

This is a static inventory and scope audit. No converter implementation,
conversion, new inference, memory measurement or image comparison was performed
for this audit. LoRA/offload workflow expansion does not take priority over the
confirmed missing model contracts above.
