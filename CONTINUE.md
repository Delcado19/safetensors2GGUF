# Project handoff

Updated 2026-12-08. Read `AGENTS.md` for working rules and artifact locations.
This handoff replaces the superseded chronological pause/resume/shutdown notes.
There is no active shutdown instruction or automatic publication step.

## Current acceptance and evidence

- Qwen Image 2.1 and Qwen3-VL-8B have a reviewed Wildcards T2I comparison
  for NoctQ V4 BF16 and the Heretic BF16 encoder. The user approved the tested
  diffusion variants and gave the encoder INT4 ConvRot Mixed visible drift.
  The remaining rendered encoder variants passed. Both F16 Mixed exports
  were blocked by size. See [the render report](docs/qwen-image21-render-validation-2026-12-11.md).

- Z-Image Base: the 2026-12-11 Aesthetic Ultra portrait (PiD off) sets the
  Workbench Base row. See `docs/zimage-base-render-validation.md` for current
  and historical results and the linked run record. The original Vanilla
  Qwen3-4B encoder was fixed throughout the December diffusion comparisons.

The user's priority is image fidelity against the unquantized reference. They
accept variations in execution when the motif remains intact. Acceptance below
applies to the displayed pairs, not all models, prompts or precisions.

| Tested setup | Result and scope | Evidence |
| --- | --- | --- |
| Full Qwen3-VL-4B original versus full Q4_K_M, direct Krea 2 reference conditioning | Three matched pairs rendered with the reflective-rubber dress prompt. Vision execution, actual DeepStack injection and diffusion text-fusion consumption verified. The user accepted the displayed pairs. Third conditioning cosine is low (0.21805), so no uniform numerical-closeness claim. | `docs/qwen-vl-direct-conditioning-comparison.md` |
| ERNIE Q4_K_M diffusion + native Ministral INT8_MIXED encoder | Three matched-seed portrait pairs rendered; user accepted the differences. No combined-route VRAM claim. | `docs/ernie-combined-image-comparison.md` |
| SDXL CLIP-L + bigG, both original-key Q4_K_M | Three matched-seed pairs with unchanged RealVisXL diffusion/VAE; user accepted them. Known optional CLIP-L projection warning only. | `docs/sdxl-combined-image-comparison.md` |
| Full Qwen3-VL-4B original versus full Q4_K_M, image-reference auto-prompt | Vision tower and all three DeepStack mergers executed. Three descriptions per variant then drove the same original FLUX.3 text encoder/diffusion/VAE/reference latents. Six 1024-pixel renders completed; user accepted the pairs. This does not qualify every VL conditioning role. | `docs/qwen-vl-reference-image-comparison.md` |
| FLUX.3 Q4_K_M, independent CLIP checks, ERNIE diffusion and full-VL forward | Direct installed-ComfyUI GPU inference/finite-output evidence; conclusions limited to the recorded setup. | `docs/gpu-inference-validation-2026-12-07.md` |
| Ministral-3-3B native INT8_MIXED Safetensors | File 6,863,603,973 -> 3,840,652,869 bytes; encoder peak allocated VRAM 6.508 -> 3.769 GiB. Whole workflow peak stayed 13.401 GiB because diffusion was unchanged. Compact INT8 storage with transient dequantization, no native INT8 compute speed claim. | `docs/ministral-int8-resource-validation.md` |

Dated JSON reports in `data/` retain settings, hashes and assertions. Repeat
scripts/logs/images are under `I:\safetensors2GGUF\tests` in the matching
`render-validation-2026-12-07`, `ministral-shrink-2026-12-07`,
`ernie-combined-2026-12-07`, `sdxl-combined-2026-12-07` and
`qwen-vl-reference-2026-12-07` folders. Outputs are under
`I:\safetensors2GGUF\conversions`; they were not installed into normal model
selectors by these December checks. Installed source models remain untouched.

The additional direct-conditioning comparison is in
`I:\safetensors2GGUF\tests\qwen-vl-direct-2026-12-08`. It uses the installed
Krea 2 reference encode with `vlm_reference=True`, not generated captions.
Its diffusion file is unchanged between pairs, not an unquantized diffusion
reference. Full masked-inpaint/crop/stitch replay remains outside that test.

For the VL comparison, pairs 0/2 are very close at the subject; pair 1 changes
face/head, garment/body placement and framing. None is pixel-identical. Four of
six captions miss the requested minimum 60 words; no captions were rewritten.
OCR is unqualified. An earlier render was aborted while the game was running;
the unchanged 1024-pixel retry completed after it closed. The exact earlier
slowdown cause remains unproven. Preserve the aborted report as historical
evidence; it is no longer an active blocker or a pending resolution decision.

The companion GGUF loaders reconstruct full floating-point weights. Their
successful renders do not prove reduced inference memory. Native Ministral INT8
is the separate path with measured encoder memory savings.

## Implemented baseline

- Quantized output size is checked before publication across Safetensors/GGUF
  backends, including original-checkpoint caps through float preparation and
  automatic repairs, and total required 5D companion size. Existing outputs
  survive rejection. Explicit float conversion is exempt. The final focused
  I/O/quantizer/provenance gate passes 193 tests; fresh native/text byte parity
  and Ruff pass. A full 1138-test gate passed before the final native companion
  extension; that extension is covered by the final focused gate, not a new
  complete-suite run.
  See `docs/quantized-output-size-guard.md`.
- Unified Workbench/API routes retain native defaults and shipped/pinned tools.
  The compiled Windows CPU K writer covers multiple diffusion families; FLUX
  direct-spool conversion avoids an unnecessary complete F16 intermediate.
  See `docs/compiled-kernel-package.md` and the associated `data/` reports.
- Extended Molbal adapters verify emitted tensor names/counts/types/shapes and
  payload checksums before atomic publication. Schematic qualification does not
  certify complete checkpoint filtering or inference for every architecture.
  See `docs/extended-adapter-validation.md`.
- Original-key companion text/diffusion loaders preserve source tensor shapes
  and buffers. Complete CLIP-L/bigG, full Qwen3-VL-4B and ERNIE construction has
  evidence; December checks extend selected cases to GPU rendering.
  See `docs/companion-loader-validation.md`.
- FLUX.3 has its separate pinned Molbal b07c7e0 snapshot and a complete 359-tensor
  Q4_K_M export/readback. Older adapters retain their own pinned versions.
  See `data/flux3-q4km-native-validation-2026-10-19.json`.
- Tokenizer inspection/explicit repair covers embedded Tekken, UMT5
  SentencePiece and native Qwen assets. Repairs use explicit healthy resources,
  separate outputs or backed-up runtime resources, with validation/rollback;
  never guessed tokenizers or implicit network fetches. See
  `data/tokenizer-check-validation-2026-10-19.json` and
  `data/tokenizer-flux3-app-validation-2026-10-19.json`.
- Latest full-suite checkpoint: 1138 tests passed on 2026-12-08 before the final
  native 5D size-accounting extension. The final focused gate passes 193 tests;
  see `data/output-size-guard-validation-2026-12-08.json` for the precise scope.
  Frontend code did not change and its build was not rerun for the size guard.

## Remaining work (planning, not automatic execution)

- **Historical checkpoint preparation — Krea 2 and Qwen Image 2.1 (2026-12-08):**
  - Installed user ComfyUI has `ComfyUI-GGUF` (city96), but no directory named
    molbal/Marduk/Krea GGUF loader was found under `custom_nodes`. This is a
    filesystem presence check, not a loaded-node/process check. Do not tell the
    user the Molbal loader is currently installed.
  - Krea conversion is implemented through the project-owned pinned Molbal
    worker `5a0a3ffa0e3eae5c6af8b0b981b660a24d5fbc04`; the ordinary city96 native
    writer intentionally rejects Krea. Stock city96 rejects Krea GGUF, so the
    successful renders used the pinned Molbal loader in an isolated profile;
    Molbal is not installed into the normal ComfyUI node tree. The scoped Krea 2
    RAW compression and motif task is complete: Q4_0 is the user-approved GGUF
    sweet spot, Q5_1 is an approved additional render, and native NVFP4 and
    NVFP4_MIXED are approved. Q8_0 was exploratory and is not required. The
    tracked result records all file sizes against BF16. The separate older
    Lustify INT8 ConvRot test is not a source-precision comparison. See
    `docs/krea2-raw-compression-qualification-2026-12-09.md`.
  - Installed Krea-associated Qwen3-VL-4B text encoder has an existing separate
    original-key GGUF route and accepted direct-conditioning/image-reference
    tests. The ordinary text-only Qwen3 family path is not a substitute for this
    full vision encoder; companion loading reconstructs float weights and does
    not prove low-bit inference-memory savings. See
    `docs/companion-loader-validation.md` and Qwen comparison reports above.
  - Qwen Image 2.1 diffusion detection and a pinned extended Molbal export route
    exist. The 2026-10-19 evidence covers 17 schematic formats with tensor
    readback, not a complete installed-checkpoint export. Separately, a Qwen
    Image Edit 2511 Q4_K_M file completed one real 512px edit on the installed
    server, but that is a different architecture/version and no source-matched
    quality comparison. Current city96 image allowlist does not include
    `qwen_image21`; do not infer that a GGUF emitted for that tag loads there.
    Evidence: `docs/extended-adapter-validation.md`,
    `data/extended-adapter-validation-2026-10-19.json`,
    `docs/conversion-safety-validation.md`.
  - Installed Qwen Image 2.1 text encoder `qwen3vl_8b_w4a8.safetensors` is a
    packed INT8/ConvRot-style source and is not one of the tested Qwen Image
    diffusion export cases. No end-to-end supported encoder route was verified
    for this exact file. The project already rejects some packed source paths
    pending explicit dequantization/metadata handling; inspect before attempting
    conversion. Header inventory: `data/installed-model-policy-headers.json`.
  - Next bounded step after reset: verify the exact installed checkpoints,
    text-encoder files, paired loader source and current ComfyUI runtime; then
    select one small/representative format for each exact installed pair. Do not
    start a full conversion or GPU render until the route is confirmed and the
    user requests the actual comparison. Compare against original at identical
    workflow/settings/seeds if quality is the question. Preserve originals.

- **Krea 2 RAW compression checkpoint (2026-12-09):** source hash
  `f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7`,
  26,283,332,608 bytes. Q4_0 (8,316,720,160 bytes) is the user-approved GGUF
  sweet spot with the pinned Molbal loader. Q5_1 (10,660,189,216 bytes) is an
  additional approved render. NVFP4 (7,217,122,456 bytes) and NVFP4_MIXED
  (8,810,461,264 bytes) preserved the motif and were approved. Q8_0 was
  exploratory and is not required. The new WF was used for Q5_1/NVFP4 variants;
  Q4_0 evidence is from the prior Testing WF revision. All selected files are
  smaller than BF16; VRAM is outside scope. Exact Raw/Turbo provenance and
  broader checkpoints/seeds are not required for this completed comparison.
  Full record: `docs/krea2-raw-compression-qualification-2026-12-09.md` and
  `data/krea2-raw-compression-qualification-2026-12-09.json`.
  Historical FP8/INT8, Q5_0 and Q8_0 records remain in the dated reports:
  `docs/krea2-fp8-mixed-safetensors-render-2026-12-08.md`,
  `docs/krea2-fixed-fp8-int8-render-comparison-2026-12-08.md`,
  `docs/krea2-raw-test-workflow-bf16-q4_0-comparison-2026-12-08.md` and
  `docs/krea2-raw-bf16-q4_0-render-comparison-2026-12-08.md`. Their I: paths
  are historical; the tracked summaries preserve settings, IDs and findings.
  The selected Krea 2 RAW storage/quality task completed on 2026-12-09: Q4_0
  is the preferred GGUF sweet spot and was approved with the pinned Molbal
  loader; Q5_1 is an additional approved GGUF render. NVFP4 and NVFP4_MIXED
  were approved against the same saved workflow and seed. Q8_0 was exploratory
  and is not a completion requirement. All selected files are smaller than the
  26,283,332,608-byte BF16 source; VRAM is outside this qualification. See
  `docs/krea2-raw-compression-qualification-2026-12-09.md` and its data record.
- First close model-coverage gaps, not optional workflow expansion. The installed
  baseline is recorded in `docs/installed-model-coverage-2026-12-08.md` and the
  associated complete JSON/CSV audit snapshot: 225 files, originally 82 candidates after
  deferring 114 LoRAs, 14 upscalers and separating 15 quarantined entries.
  Confirmed first gaps are unknown MOSS diffusion and hybrid Qwen3.5 encoder
  misclassification. The DaSiWa Anima v2 diffusion and Qwen3-0.6B-Base
  encoder comparisons are recorded in
  [Anima render validation](docs/anima-render-validation-2026-12-09.md).
  Other Anima variant contracts, full
  Wan video qualification and GGUF application inputs follow. This is static
  evidence, not 82 working quantization routes. Matching output loaders and
  local hardware feasibility are gates. Target consumer gaming GPUs (16 GB main
  target, 24/32 GB tiers), with RAM offload allowed. The latest scope is image/video
  generation models and their associated text encoders only. Exclude standalone
  CLIP-Vision, ControlNet/model patches, PuLID, detection, segmentation, RIFE,
  embeddings, audio and standalone LLM/projector roles. Integrated vision in
  associated VL text encoders remains included. Defer LoRAs and upscalers,
  and preserve existing tested paths. The earlier user scope
  decision excludes VAE conversion/quantization, including preview decoders:
  removed 8 VAE and 5 preview-decoder files, leaving 69 before the latest narrowing.
  The original matrix retains its historical 82-file classification; excluded
  auxiliary roles and VAEs are no longer implementation TODOs.
- Broaden image fidelity only on request: other motifs/checkpoints/precisions,
  offload and complete custom workflows. LoRA work is deferred. Current proof is direct-node
  execution, not browser/server or clean-machine qualification.
- Qualify other extended architectures and VL roles using representative full
  checkpoints. Preserve the full-VL versus explicit text-only distinction.
- Finish clean-machine/installer and non-Windows distribution/runtime checks;
  assess full-model peak memory and comparative throughput where still unmeasured.
- Continue unified-converter consolidation without replacing working routes.
  Retain model-specific precision policies and explicit backend/language choices.
  Selective consolidation or maintained forks remain alternatives to assess.
- Retain the deferred ZIT portrait comparison; do not incur reconversion costs
  without a new request. Historical still-life evidence remains valid.
- Retained roadmap items whose completion is not established by this handoff:
  local browser **New folder** action; optional Linux Secret Service credentials
  with session-only fallback and no silent plaintext storage; interoperable
  city96/Molbal loader dispatch with unique node IDs and preserved workflows.
  Existing companion loaders do not establish universal format interoperability.

## Research and historical evidence index

Detailed measurements belong in their existing reports, not the instruction
chain. Consult the relevant topic before relying on old performance or quality:

- Consolidation/policy: `docs/converter-consolidation-inventory.md`,
  `docs/converter-reference-analysis.md`,
  `docs/converter-native-reference-comparison.md`,
  `docs/converter-policy-comparison.md`.
- Shared block math and native/full-model parity: `docs/shared-q4-pilot.md`,
  `docs/shared-q5-pilot.md`, `docs/shared-q6-pilot.md`,
  `docs/flux-q4m-full-model-validation.md`,
  `docs/flux-q5-full-model-validation.md`,
  `docs/flux-q6-full-model-validation.md`,
  `docs/flux-compiled-kernel-full-model-validation.md`.
- CPU performance and direct spool: `docs/q6-chunk-benchmark.md`,
  `data/compiled-kernel-performance-validation.json`,
  `data/compiled-kernel-direct-preparation.json`,
  `data/flux2-q2-direct-conversion.json`. Slice speedups are not full-model
  speedups; old sequential timings are not controlled comparisons.
- Q2 image comparisons: `data/flux-q2-user-render-comparison.json` and
  `data/snofs-q2-same-seed-render-comparison.json`. The same-seed Snofs follow-up
  supersedes the earlier mixed-seed comparison; two Q2 exports were
  pixel-identical, with shared drift against the original.
- Dependency ownership and offline export: `docs/krea2-backend-preparation.md`,
  `data/compiled-kernel-export-qualification.json`, `third_party/` manifests.
- Cleanup: `data/i-drive-cleanup-2026-10-18.json` and
  `data/test-artifact-cleanup-2026-10-19.json`. Old generated model paths may no
  longer exist; preserved reports are not permission to repeat deletions.

## Working-tree boundary

The current uncommitted work includes runtime reports, instruction cleanup and
the output-size guard's product code, tests and docs. No commits or pushes were
performed. Installed source models and ComfyUI files remain unchanged.
Recheck Git state and live processes at the next session; do not interpret an
old note about a running Workbench or a required restart as current machine state.
