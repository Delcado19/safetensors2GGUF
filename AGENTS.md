# Agents & Automation

## Session start

Read `CONTINUE.md` for current status and open work. It supersedes historical
pause, shutdown and one-session publication instructions. A recorded TODO is
planning context, not authorization to start it. Keep this file focused on
working rules; put measured results in `docs/` and immutable reports in `data/`.

## Local sources and artifacts

- ComfyUI: `G:\ComfyUI-Easy-Install\ComfyUI`; source models are under `models`.
  Preserve installed originals and user workflows.
- Put agent tests and conversion artifacts on `I:\safetensors2GGUF`:
  `tests` for ad-hoc pytest bases, `conversions` for large model outputs.
- Preserve the ignored `build` junction to `I:\safetensors2GGUF\build`.
  Use `UV_CACHE_DIR=I:\safetensors2GGUF\uv-cache` with uv.
- Recheck free space before large conversions. Historical artifact paths may
  have been cleaned; see `data/test-artifact-cleanup-2026-10-19.json` before
  assuming an old model output still exists. Do not repeat cleanup implicitly.

## Conversion contracts

- Scope is locally runnable image/video generation models and their associated
  text encoders, with matching output loaders. RAM offload is allowed; target
  consumer GPUs, primarily 16 GB with 24/32 GB tiers. Defer LoRAs and upscalers.
  Exclude standalone CLIP-Vision, ControlNet/model patches, PuLID, detection,
  segmentation, frame interpolation, embeddings, audio and standalone LLMs.
  Preserve integrated vision components of associated VL text encoders.
  Exclude VAE conversion/quantization, including preview decoders: the user
  considers their storage savings insufficient. Existing workflow VAEs stay intact.
  Read `docs/installed-model-coverage-2026-12-08.md` and its complete file matrix
  before claiming coverage. A source loader is not proof of quantized-output
  compatibility; do not exclude by file size or claim untested hardware support.
- Preserve working diffusion and text-encoder routes while extending the unified
  converter. Keep per-model precision protection, progress/cancellation, atomic
  publication, overwrite guards and post-write validation.
- Essential tools must be project-controlled: complete pinned sources, required
  dependencies, licenses/provenance, checksums and tested binaries or reproducible
  build instructions. A URL, gitlink or ignored cache alone is insufficient.
  Normal conversion must use shipped/pinned tools without upstream fetches or
  runtime compilation. Explicit maintenance and optional model downloads are
  separate operations.
- Do not silently adopt the frozen Molbal NumPy K math: positive-only ramps clip.
  See `docs/converter-reference-analysis.md` and the verified bundled kernel.
- Preserve full vision/DeepStack tensors for full-VL exports. Explicit
  `Q8_CR_TEXT_ONLY` is language-only and must never be advertised as full VL.
- Original-key GGUFs require the companion loaders; do not assume stock city96
  compatibility. Companion loaders reconstruct floating-point weights and are
  not low-bit inference kernels. File shrinkage alone proves no VRAM reduction.
- The user rejects quantized outputs larger than their originals and expects
  resource savings. Preserve the pre-publication size guard across backends,
  intermediate stages and required companions. See
  `docs/quantized-output-size-guard.md`; file size alone proves no VRAM saving.
- Preserve historical measured reports and hashes. Requalify changed code with
  new reports; do not rewrite old evidence to claim current qualification.

## Checks and hooks

Run checks appropriate to the changed behavior. Local pytest command:

```powershell
$env:UV_CACHE_DIR = 'I:\safetensors2GGUF\uv-cache'
uv run python -m pytest --tb=short -q --basetemp build/pytest-hook -p no:cacheprovider
uv run ruff check .
# In frontend, when frontend behavior changes:
npm run build
```

`.claude/settings.json` currently configures a deterministic pre-commit pytest
command hook. It writes `build/pytest-hook-last.log`, allows exit codes 0/5 and
blocks other codes; it does not repair failures. The definition at
`.claude/agents/docs-agent.md` exists but is not registered in that settings file.
Do not assume it runs automatically or that Claude hooks run in Codex.
Check staged code comments/docstrings and applicable README/CHANGELOG/docs before
committing. Local Claude permission settings are ignored by Git.

`.github/workflows/ci.yml` checks the Linux launcher separately and runs Windows
pytest, Ruff and the Node 22 frontend build. CI owns its runner-local test base;
the I: requirement applies to this workstation.

## Runtime test defaults

For requested visual comparisons, follow `docs/comfyui-render-comparison-runbook.md`.

### Complete model and encoder matrix

- Every diffusion-model validation run must cover the complete format matrix
  for the diffusion model and all of its associated text encoders. Run each
  executable format through conversion and the matching ComfyUI loader.
- Compare file sizes against the corresponding BF16 or FP32 original whenever
  one is available. Record the exact reference file and byte size. If neither
  is available, identify the available reference and its precision explicitly.
- Close every cell for the tested setup before calling the run complete. Record
  a render result, a concrete conversion or runtime failure, or a verified
  technical reason why the format cannot execute, such as a size-guard
  rejection or a missing export route. A completed run has no `Untested` cells.

Native `INT4_CONVROT_MIXED` is a production diffusion safetensors target.
Keep eligibility/planning/writing consistent and preserve source precision on
fallback. Use `scripts/check_int4_native.py` with the installed ComfyUI Python
to check Kitchen storage compatibility without model inference. Runtime evidence
is checkpoint/workflow-specific; do not start new ComfyUI renders unless requested.
For historical Base evidence, read `docs/zimage-base-render-validation.md`
for the 2026-10-09 ten-format portrait batch, including plain NVFP4 anatomy failure.
The user requested deletion of the Base batch images on 2026-10-10; only
workflow/API snapshots, metrics, logs and the written findings remain.

### Standard visual comparison prompt

Use this user-approved prompt for future quantization image comparisons unless
the user specifies another prompt:

> A gorgeous adult woman leaning against a motel doorway at night, full body,
> both hands visible, wearing a short black dress made of reflective rubber and
> heels, neon sign glowing behind her, wet pavement reflections, smoky cinematic atmosphere, sultry
> expression, dark noir sensuality, realistic skin, premium cover art, masterpiece.

Keep the same workflow and fixed seeds across reference and quantized runs.
Assess face, expression, pose, anatomy and image quality. Small changes in
reflections, texture or lighting alone do not justify a Visible drift warning.
Record meaningful observed changes and limit conclusions to the tested setup.
The user deferred the ZIT portrait comparison to avoid reconversion costs;
do not resume it without a new request. Existing still-life evidence remains valid.

Prefer an existing matching workflow from the installed user workflow folder,
using a named isolated copy and preserving sampler/steps/CFG/resolution/LoRAs.
Change prompt and necessary model/loader/output references only. A grouped GGUF
Untested cell means one representative precision (Q4_K_M by default), not all
GGUF precisions, unless the user explicitly requests them.
