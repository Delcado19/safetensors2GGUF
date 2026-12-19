# React workbench migration

Linux users can start with `sh ./start_gui.sh`. The launcher checks `uv`, reports
missing first-build Node/npm prerequisites, builds a missing frontend using the
lockfile, and executes the foreground server with `uv run --frozen`. It accepts
invocation from other directories, including paths with spaces. Open the printed
loopback URL manually; Ctrl+C stops the server. It does not install uv, open a
browser automatically, or reuse an existing server. The CI Linux launcher job
checks POSIX syntax and stub-tool startup/error behavior without installing model
dependencies. This is launcher validation, not Linux conversion/runtime evidence.

The React/TypeScript/Vite frontend and FastAPI backend now cover diffusion
models, text encoders, extraction, GGUF repair and Hugging Face/Civitai downloads. Workflows use existing algorithms
and atomic output writers.
The React workbench is the only web frontend; Gradio is no longer required.

## Run with uv

```bash
uv sync --dev --frozen
cd frontend
npm ci
npm run build
cd ..
uv run python web_api.py
```

Open http://127.0.0.1:8765. The production frontend is served by FastAPI;
Node/npm is only needed to build it. On Windows, `npm.cmd` avoids PowerShell
execution-policy restrictions without changing the policy.

For frontend development, keep the API running and run `npm run dev` in
`frontend`. Vite serves http://127.0.0.1:5173 and proxies `/api` to port 8765.
Use `--port` to change the production API port (update the Vite proxy when
changing the development API port).

## Current scope

- Local file/folder browser; models are never uploaded through the browser.
- GGUF and safetensors conversion with existing format and precision registries.
- On-demand architecture inspection and size estimates; no model loading on
  each keystroke. Changing inputs invalidates the previous estimate.
- Background conversion, progress, bounded technical logs, cooperative cancel,
  output path, and recent job history.
- Light/dark appearance, responsive layouts, native keyboard-accessible controls,
  native modal focus management, reduced motion/transparency and contrast support.
- Advanced executable, thread, intermediate-file and overwrite settings.

Native INT4 ConvRot mixed precision is offered for diffusion safetensors output.

## Format names and selection

The Workbench uses one shared display formatter for conversion/extraction selects,
compatibility headers/cells, output preview and job history. Numeric format names
are uppercase; lower-case filenames/loader identifiers are not rewritten.

| Workbench display | Internal key | Meaning |
| --- | --- | --- |
| FP16 | `F16`, encoder `F16_ST` | Half-precision float; GGUF calls the type F16 |
| FP32 / BF16 | `F32` / `BF16` | Floating-point GGUF outputs |
| FP8 (E4M3) | `FP8` | Scaled `float8_e4m3fn` safetensors |
| INT8 + ConvRot | `INT8` | Native `int8_tensorwise`, rotated on eligible linear layers |
| NVFP4 | `NVFP4` | NVIDIA FP4 with block scaling |
| … · mixed precision | Existing `*_MIXED` | Model-specific protected weights retain source precision |
| Q4_K_M, Q6_K, etc. | Unchanged GGUF keys | GGUF-specific quantization names, not interchangeable with NVFP4/INT4 |

Native option groups separate floating-point / Q8 / K-quant GGUF choices and
standard / mixed-precision safetensors policies. Options contain only short
names; the selected format's details and protection policy appear underneath,
linked with `aria-describedby`. Even standard policy keeps mandatory loader/
shape-compatible tensors. API format registries supply the allowed keys;
display changes do not alter writers, output suffixes, metadata or API payloads.

“Mixed” is used by upstream publishers (for example Comfy-Org's
[`fp8mixed` files](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/main/split_files/diffusion_models)
and [`nvfp4_mixed` file](https://huggingface.co/Comfy-Org/Ideogram-4/blob/main/diffusion_models/ideogram4_nvfp4_mixed.safetensors)),
but those names alone do not specify the same protected layers/scaling/runtime
recipe as this tool. Common numeric terms do not make every community suffix a
portable format contract. The native
[INT8 tensorwise/ConvRot format](https://github.com/Comfy-Org/comfy-quants/blob/main/docs/formats/int8_tensorwise.md)
also distinguishes INT8 storage from the optional rotation procedure.
Civitai was not directly accessible during this naming review; no exhaustive
cross-site naming survey is claimed.

The diffusion matrix includes selectable **INT4 + ConvRot / mixed precision**.
The guide uses the full desktop workspace width. Equal-width centered format
columns fit at 1366px and wider with normal text sizing; compact displays and
increased text sizing retain horizontal scrolling rather than shrinking labels.
INT4 cells show details and can prepare the native mixed conversion target.

The guide's INT4 card records scoped SDXL render/LoRA/offload and ZIT evidence
without promoting untested families. It explains required native ComfyUI
`convrot_w4a4` support, Kitchen `TensorCoreConvRotW4A4Layout` (tested 0.2.36/0.2.37)
and NVIDIA SM 7.5+ for native compute. Conversion uses the existing PyTorch
dependency; the target ComfyUI runtime is a separate environment.
Both INT8 and INT4 ConvRot are selectable. ConvRot itself is not a bit width.

## Interactive compatibility matrix

The Text encoders view lists associated diffusion models beneath each encoder
name. The **Diffusion model** filter shows the encoders associated with a
selected model, including encoders shared across families. Cell details still
give the checkpoint and workflow scope for individual results.

The Workbench now uses `build_workbench_support_tables()` to project shared
records onto explicit model/profile variants. Model titles omit Family; the
internal architecture/family identifier appears on a separate muted line.
Centered headers split format and policy: `FP16` / `mixed precision`, `INT8` /
`+ConvRot`, and `INT8 + ConvRot` / `mixed precision`. This is presentation only;
API conversion keys, writer metadata and file naming are unchanged.

Video diffusion formats show **Untested** until a current render comparison is
qualified. Cosmos-Predict2 has its own video row because the shared architecture
also covers the tested Anima image model. Archived Wan renders are documented in
[the changelog](../CHANGELOG.md).

Z-Image Base / Lumina 2.0 shows the user-approved classifications for the
2026-12-11 Aesthetic Ultra portrait with PiD off. Earlier workflow findings
remain in [the render report](zimage-base-render-validation.md). F16 Mixed
shows the oversized-output indicator for the installed BF16 checkpoint.
The Z-Image Turbo row scopes evidence to the `z_image_turbo` profile.
**Use format** transfers the profile for safetensors. GGUF selection resets
the safetensors profile to auto.

FLUX.3 Klein and Qwen3-VL-4B / FLUX.3 Klein have scoped T2I approval for all
rendered conversions. Both F16 Mixed cells show the oversized-output indicator.
See the [diffusion report](flux3-klein-t2i-render-validation-2026-12-11.md) and
[encoder report](flux3-qwen3-vl-4b-render-validation-2026-12-12.md) for the corresponding GGUF loaders.

The **Qwen Image Edit 2511** and **Qwen2.5-VL-7B / Qwen Image Edit 2511**
rows use the Rapid AIO v23 FP8 comparison from 2026-12-13. The user approved
all ten renders at 100% motif fidelity. Each run replaced one component and
kept the AIO counterpart and VAE fixed. F16 was pixel-identical to the FP8
render reference. The diffusion matrix displays the specific 2511 row
because the legacy `qwen_image` family row combined older 2511 evidence
with architecture defaults. The converter registry still uses `qwen_image`.
The encoder matrix displays model-specific rows for Qwen2.5-VL-7B and
Qwen3-VL. The family identifiers remain available to the converter.
The displayed file-size ratios compare the measured
AIO exports against the Comfy-Org BF16 distribution files
([diffusion, 40,861,031,560 bytes](https://huggingface.co/Comfy-Org/Qwen-Image-Edit/blob/main/split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors)
and [encoder, 16,584,415,576 bytes](https://huggingface.co/Comfy-Org/Qwen-Image/blob/main/split_files/text_encoders/qwen_2.5_vl_7b.safetensors)).
The follow-up converted the explicit local FP16 upcasts to FP8, INT8 and
their Mixed variants for both components. The diffusion F16 Mixed export
was byte-identical to its FP16 input and rendered pixel-identically to
the FP8 AIO reference. All nine follow-up exports rendered. The 8-bit
variants preserved the noir motif, strapless dress and overall pose, with
detail differences. The encoder FP8 and INT8 pairs each rendered
pixel-identically to their Mixed variant. The encoder form has no F16
Mixed route.
The supplied graph exercised text-to-image at one seed, with no image
conditioning or simultaneous replacement of both components. The
[validation record](../data/qwen-image-edit-2511-aio-validation-2026-12-13.json)
preserves settings, sizes, hashes, render IDs and the scope of the user
approval. The local images and model outputs were scratch artifacts.

Qwen Image 2.1 and its Qwen3-VL-8B encoder use the
[reviewed Wildcards T2I comparison](qwen-image21-render-validation-2026-12-11.md).
All rendered diffusion formats were approved. The encoder's INT4 ConvRot Mixed
result shows visual drift. Both F16 Mixed cells show the oversized-output indicator.

The Mistral table distinguishes the full 40-layer base encoder from the FLUX.2
30-layer pruned packaging. Only the pruned row carries the recorded quantized
safetensors render results; the full row does not inherit them. GGUF remains
blocked by the existing production family guard: full encoder integration and
pruned configuration/export handling are shown as pending, not as universal
upstream format failures. This presentation split does not implement the missing
model detection/configuration work.

The guide uses a question mark for **Untested** and a blue symbol for
**Larger than source**. Cell details identify the tested model and loader where
applicable. **Krea 2 RAW** uses the approved Q4_0 with the Molbal loader.
Inspect the Krea source to expose its source-specific Q4_0 menu option.
The [RAW safetensors follow-up](krea2-raw-safetensors-followup-2026-12-19.md)
records user approval for F16 and INT4 ConvRot Mixed. The size guard rejected
F16 Mixed at 3,584 bytes larger than the RAW BF16 source.
Its separate Qwen3-VL-4B row includes the reviewed encoder results, with
INT4 ConvRot Mixed rejected for material and subject changes. The Vanilla
Qwen3 4B / Z-Image Base/Turbo row shows the pairing for both models. Its format
approvals come from the Aesthetic Ultra Z-Image Base comparison. The ERNIE
Q4_K_M cell records drift observed in the combined diffusion and encoder
comparison. The separate Ministral-3-3B INT8 Mixed cell records the successful
render with fixed diffusion.
See [Krea 2 RAW](krea2-raw-compression-qualification-2026-12-09.md),
[full-VL encoder exports](architecture.md), [Z-Image Base](zimage-base-render-validation.md)
and [ERNIE](ernie-combined-image-comparison.md).

The [unsupported-entry upstream audit](unsupported-matrix-audit.md) reviews all
negative cells as of 2026-10-06. Some grouped claims are stale or overbroad;
that review does not imply new runtime validation or silently unblock exports.

**Format guide** opens the shared project support matrix first, followed by the
format overview. Choose diffusion models or text encoders, search a public model
name/internal architecture, and optionally filter by evidence classification.
The filter retains rows with at least one matching cell; other cells remain
visible so alternatives can be compared. No matching rows show an explicit
empty state. Tables use native captions and row/column headers, sticky model
names, focusable horizontal scrolling and labeled cell buttons.

Select a cell to read its classification and available support reason in a
visible detail card. The underlying registry's four states remain unchanged: verified,
caution (visible drift), bad (unsupported/tooling gap or negative render evidence),
and unknown (untested). Reasons are reused from `model_support.py`; the UI adds no
new evidence. Verified can reflect render tests or implementation reasoning and
does not imply every release, quantization level or runtime configuration was
tested. The matrix omits legacy theoretical savings percentages; estimates
belong to source inspection. NVFP4 hardware requirements still apply.

Earlier Qwen Image Edit 2511 comparisons recorded NVFP4 Mixed and INT8 Mixed
detail drift on separate checkpoints and workflows. The GGUF cell for
FLUX.2 Klein 9B's Qwen3-8B Vanilla encoder represents the user-approved
Q4_K_M render (job `c4c01b46-eb35-48f7-bb6f-4baf33b7cfd7`). The user also
approved the INT4 ConvRot Mixed render (job
`ac677cfb-221d-43ca-9021-fcfbd769887b`). An earlier Q5_K_M comparison
recorded minor conditioning drift. The FLUX.2 Klein 4B encoder row leaves
quantized formats untested for that pairing. The Vanilla Qwen3-4B
render results are on the Z-Image Base/Turbo row.
The FLUX diffusion row records user visual approval for INT4 ConvRot Mixed
on FLUX.2 Klein Base 9B. Local ComfyUI recorded a successful render with
`flux-2-klein-base-9b-INT4_CONVROT_MIXED.safetensors` (job
`a8403860-8f8d-4967-9f3b-b1a23c26255c`). The approval is scoped to Klein
Base 9B.
Wan's UMT5-XXL row follows the current video qualification policy. The
historical comparisons remain in the [changelog](../CHANGELOG.md).
The text-encoder matrix disables F16 Mixed because the conversion form
offers plain F16. Cells with measured oversized plans retain that indicator.
Z-Image Turbo NVFP4_MIXED under `z_image_turbo` has a **Profile-dependent drift**
marker: its usable two-prompt result does not clear older default-policy family
failures or unlock the generic bad cell. AuraFlow facial detail and UMT5 blink
timing observations are also explicit. These updates reuse recorded evidence;
they are not new render results and do not change quantization/protection math.

Visible drift depends on the checkpoint, layer policy, inputs and sampling
workflow, not bit width alone. Do not extrapolate one model/seed to every family.
Diffusion quantization research identifies architecture/timestep effects
([Q-Diffusion](https://arxiv.org/abs/2302.04304)) and channel/sample/temporal
variation ([Q-DiT](https://arxiv.org/abs/2406.17343)). Those papers support the
general sensitivity explanation, not certification of our NVFP4 implementation.

**Use format** selects the model category and output container, clears the
previous destination/base override, applies the row's profile (auto for GGUF), and focuses the conversion model
type. It never starts conversion or identifies the source. The user must choose
a source matching the selected family. GGUF represents grouped precisions and
selects Q4_K_M; text-encoder F16 selects `F16_ST` safetensors; other safetensors
keys pass through unchanged. Known bad combinations disable this handoff, while
their explanations remain accessible. Unknown/caution selections retain their
existing classification, not an implied endorsement.

`GET /api/support` uses the existing session token/origin guard and returns
`diffusion`/`text_encoder` objects with format keys and scoped rows/reasons.
Rows have unique `id` values, source `arch`/`family`, optional `precision_profile`,
and optional cell `__label`/`__pending`/`__scope`/`__format` presentation metadata.
The frontend loads it once per mounted guide, without model loading or network
requests to upstream model providers. Reopening the guide retries a failed load.
No new dependency or decorative table/navigation animation was added.

## Hugging Face downloads

Open **Downloads**, select **Hugging Face**, enter a model repository ID (`organization/model-name`)
and a revision (default `main`), then choose **Inspect repository**. Inspection
reads metadata only: checkpoint folders, safetensors file counts, total shard
bytes when available, and the resolved commit. No tensors download at this step.
Changing the repository or revision invalidates the plan; stale replies cannot
replace it. When several folders contain checkpoints, choose one explicitly.
The empty folder is the repository root, distinct from an unspecified selection.

Choose a local **Download folder** and start **Download checkpoint**. Only the
selected folder's safetensors files download and merge. The merged name is the
folder's last segment, or the repository name for root weights. The final file
is published atomically, and replacement requires the overwrite checkbox.
The existing streaming merger keeps one tensor in memory at a time, preserves
safetensors metadata, and rejects duplicate tensor keys or conflicting metadata.
The UI pins downloads to the inspected commit; API downloads resolving a branch
or tag also pin that revision before downloading shards.

The download and merge need space for both staged shards and the merged output.
Active downloads show the real transfer/merge phase with shard counts and
**Working**, without pretending shard counts are byte percentages. Cancellation
is cooperative: it waits for the current Hub transfer, then checks between shards,
during merge and before publication. Errors/cancellation leave partial shards in
`.hf_download_<repo-id-with-underscores>/` for a retry; success removes the staging
directory. A retry resumes where the Hub's local download metadata permits it.
It is not persisted job recovery; restarting the server clears job history.

Authentication stays server-side: `HF_TOKEN` takes precedence, then
`CODEX_HUGGINGFACE_API_KEY`, otherwise the Hub's stored login (for example
`uv run hf auth login`). The UI exposes only a credential-availability boolean;
it does not accept or return tokens. Gated repositories may require accepting
the model's conditions on Hugging Face. Transport/access errors return controlled
messages without response headers or signed URLs. No environment credentials are
written to configuration or project files.

Protected endpoints:

- `POST /api/hf/inspect`: `source` (repo ID), optional `revision`; returns repo ID,
  resolved revision and folder groups (`subfolder`, `files`, `bytes`).
- `POST /api/hf/download`: same source/revision, required `destination` directory,
  optional `subfolder` (`null` auto-selects only an unambiguous repository; `""`
  selects root explicitly) and `overwrite`; returns a 202 shared job snapshot.
- `/api/jobs` history/state/cancel applies to downloads too. Conversion, extraction,
  repair and download all share the same one-worker limit.

This feature downloads single-checkpoint safetensors weights, not a complete Hub
repository, tokenizer or Diffusers pipeline. GGUF files are not downloaded by this
merger. Multiple complete checkpoints in one folder are unsupported; duplicate
keys are rejected. A successful download is not a new ComfyUI compatibility or
render guarantee; choose an architecture/loader supported by your workflow.

The integration follows the official [Hub API](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api)
and [file-download API](https://huggingface.co/docs/huggingface_hub/package_reference/file_download).
It uses the already installed Python library; no new runtime dependency was added.

## Civitai downloads

Download forms retain their in-memory preparation when switching providers or
visiting other views. Hidden forms are excluded from interaction and accessibility
navigation; a page reload still clears this process-local UI state. During a job,
the inspector prioritizes running-worker progress/cancellation while separately
showing any selected historical result. Live polling drives the connection badge;
failures show retrying/disconnected status and recovery clears that error. A rotated
engine session token is reloaded after restart without clearing form drafts; a job
lost with the old engine is explicitly marked unavailable instead of staying busy.

Compatibility-cell details appear near the filters, receive keyboard focus and
scroll into view immediately. Disabled/unsupported format guards remain intact.
The light theme uses a dedicated `#356020` focus color rather than the pale accent,
with more than 3:1 contrast on the adjacent surfaces. Navigation, keyboard actions
and functional progress remain immediate; this fix introduces no new motion.

The download page shows Hugging Face and Civitai as two visible provider buttons,
with a checkmark and pressed state indicating the active source. Credential setup
shows a persistent inline confirmation near **Use key**, including whether a
variable, vault entry, or direct key was used. Feedback is announced to assistive
technology and never reveals the key. This confirms local configuration only;
model access is checked when inspecting/downloading. Editing input or selecting a
different credential source clears the old confirmation.
Credential status is also shown next to **Download / resume**, which requires a
configured key. **Configure API key** focuses the credential selector, or the retry
button when its status is unavailable. Failed initial status requests offer
**Retry credential status**; recovery preserves inspected model/file preparation.

`scripts/validate_ui_audit.py` exercises these UI contracts against a running
Workbench using simulated jobs/credential responses. It never submits real model
work, cancels real jobs, or writes real credentials. Run with
`uv run --with playwright python scripts/validate_ui_audit.py --url http://127.0.0.1:8765`;
the script uses installed Microsoft Edge in headless mode.

Open **Downloads → Civitai**. Enter a version ID, a model link containing
`modelVersionId`, or a direct `/api/download/models/<version>?fileId=<file>` link.
Inspection lists safetensors/GGUF model files with SHA256; select one and start
**Download / resume**. Browser links containing tokens are rejected. Keys are set
in the separate write-only credential form, used only by the server, and never
included in job parameters, history, logs or transport error messages.
Diffusion weights may use Civitai's `Model`, `Diffusion Model`, or `UNet` file
labels; all three are supported. Training-data files and files lacking a valid
SHA256 or safe safetensors/GGUF filename remain excluded. The reported Krea Center
version `3148254`, file `3032128`, uses `UNet` and passes live metadata inspection.

Credential priority is session override, `CIVITAI_API_KEY`, `CIVITAI_TOKEN`,
`CODEX_CIVITAI_API_KEY`, then the Windows generic credential
`safetensors2GGUF/Civitai`. Saving in Credential Manager is explicit. Environment
changes normally require restarting the server; manual session input overrides
an older inherited environment. Clearing the override restores stored credentials.
The credential selector starts at **Choose credential source…** with input and
**Use key** disabled. Choose **API key**, **Environment variable**, or **Windows
Credential Manager** and enter the corresponding key, arbitrary variable name,
or arbitrary generic credential name. Only direct API keys are masked; reference
names remain visible for typo checking. Only the selected
source is resolved into a session override; direct keys are never interpreted as
variable names. Missing references preserve the previous key. Windows Credential
Manager is disabled on other platforms and never enumerates entries. Optional
persistence is available for direct keys only, writing the default target above.
The input clears after submission; **Clear session key** separately removes the
override. Automatic fallbacks remain compatible but do not limit reference names.
After updating the source selector, restart the Workbench server and reload the
browser: an older running backend rejects the new `source` field. Safe setup
errors distinguish missing process variables from missing vault entries without
echoing either reference names or keys. Environment changes may also require
restarting the launcher terminal so the new server inherits the updated values.

The downloader retains `.civitai-<version>-<file>-<sha256>.part` on cancellation
or failure. Restart the same file in the same folder to resume; job history itself
is process-local. Resume requires HTTP 206 with the exact requested start byte
and a consistent total. A 200 response at a nonzero offset is never appended.
Connection failures, timeouts, HTTP 408/429/5xx and expired signed storage links
retry with fresh links and alternating `.red`/`.com` domains, up to four total
attempts with 1/2/4-second cancellable waits. Model API 401/403/404 stop immediately.
Only HTTPS redirects to Civitai domains and the observed, pinned Civitai
Cloudflare R2 account host are accepted; storage requests receive
no API key. Cancellation checks between chunks and during hashing; a blocked
network read may take up to the 20-second socket timeout to return.

The complete SHA256 is checked before atomic publication. Existing files require
explicit replacement and remain intact on failures. Failed-checksum partials stay
for diagnosis; choose a new folder for a clean download. Completed partials matching
the advertised metadata size can finish verification without another transfer.

Protected endpoints:

- `GET/POST /api/civitai/credentials`: presence/source status or write-only key
  update (`key`, `source`: `direct`/`environment`/`windows_vault`, optional `persist`
  for direct keys); omitted source defaults to direct for older callers. Responses
  are not cached and expose no key or reference name.
- `POST /api/civitai/inspect`: `source`; returns version and safe file choices.
- `POST /api/civitai/download`: `source`, `file_id`, `destination`, optional
  `overwrite` and `format`; returns a 202 shared job snapshot. Keys are resolved
  at worker start; changing a key does not affect an already running transfer.

Live evidence from this session: version `3276318`, file `3160899`
(`solstice_v2_3160899.safetensors`, 13,141,730,784 bytes) downloaded in two
connections. The first transferred 32 MiB; the second returned
`206 bytes 33554432-13141730783/13141730784`. Full SHA256 matched
`97877b10e14dfd203eba0b06f89d4aafc21b42bc5ccebd5aa71a4d29300ccb3b`.
That standalone test establishes server resume for this file, not a live
fault-injection test of the Workbench fallback or a ComfyUI loading guarantee.
The implemented metadata/redirect/range path also passed a live read of the last
64 bytes of that same file through Civitai's Cloudflare R2 storage redirect.
Automated tests cover interruptions, ignored/wrong ranges, domain fallback,
cancellation, restart recovery, SHA256 mismatch, output preservation and secrets.

## Extraction and repair

Open **Extract & repair**, choose an operation, and select a local source:

| Operation | Source | Destination / behavior |
| --- | --- | --- |
| Extract components | SDXL safetensors checkpoint | Automatically compare selected components; reuse identical local references or export VAE to `vae/`, CLIP-L/G to `clip/` |
| Extract diffusion model | Safetensors checkpoint | Existing conversion filters diffusion keys and writes to `diffusion_models/` |
| Repair pad tokens | Older Lumina2 GGUF | Reshape 1D `x_pad_token` / `cap_pad_token` to `[1, D]` in a separate GGUF |
| Restore 5D tensors | Quantized GGUF | Insert original sidecar tensors as F32 in a separate GGUF |

The models root defaults to the nearest ancestor named `models`, otherwise the
checkpoint's directory. Repair defaults to `<source-stem>-fixed.gguf`; a supplied
output folder uses the same filename. 5D restoration accepts an optional explicit
safetensors sidecar, otherwise uses the existing GGUF-metadata/legacy fallback.
Diffusion GGUF K-quants require the detected llama-quantize executable; set up the
converter through the existing installation guide if it is unavailable.

`POST /api/tools` accepts `operation`, `source`, `destination`, `overwrite`,
`components` (`vae`, `clip_l`, `clip_g`), `reuse_identical` (default true), optional `sidecar`, and diffusion
`container` / `format`. It returns the same 202 job snapshots as `/api/jobs` and
uses the same token/origin checks and one-worker limit. Comparison results are
structured under `result`; component paths appear in `outputs` as they publish.
Component export/comparison has no backend percentage callback, so active jobs
show **Working**. Comparison is local reference evidence, not image-quality proof.

There is no separate Compare components task in the Workbench. Extraction hashes
normalized tensor names, shapes, datatypes and bytes with SHA-256, after the
existing CLIP-G layout mapping. File metadata and tensor ordering do not matter;
precision differences and extra/missing tensors prevent reuse. The candidates
are `vae/sdxlVAE.safetensors`, `clip/clip_l.safetensors` and `clip/clip_g.safetensors`
in the chosen models root. A matching filename does not prove stock provenance.
The shipped `data/sdxl_stock_components.json` recognizes the official SDXL 1.0
VAE/CLIP-L/CLIP-G FP32 files and their direct FP16/BF16 casts, without local
reference files. Provenance includes official Hugging Face URLs and verified
whole-file SHA256. `scripts/check_stock_components.py I:/ --verify` reproduces
all nine normalized fingerprints from the verified original files, read-only.
See [stock provenance and normalization](sdxl-stock-components.md).
Missing/unreadable local references do not block stock recognition or extraction.
Unregistered hashes mean unknown stock identity, not inferior quality.

The official VAE uses Diffusers naming/Linear attention weights. Both official
references and embedded VAE tensors normalize to the original SDXL naming and
1x1 attention Conv shapes using ComfyUI's mapping. CLIP-G uses the existing
QKV split/projection transpose. No reference files are downloaded at runtime.
Recognition alone never skips export: reuse still requires an identical local
file that ComfyUI can actually load. Other VAEs/encoders and mixed-dtype or
indirectly rounded variants remain outside this exact-match registry.

Reuse is enabled by default in the Workbench/API and can be disabled to export
separate files. Results show comparison status, actual export/reuse action and
paths; hashes and counts are available in Comparison details. Reused references
are never overwritten. The Python extraction helper keeps reuse opt-in for
existing callers. The `analyze` API operation remains a read-only diagnostic
with optional numeric differences; extraction avoids those costly calculations.

All selected component destinations are preflighted before export. Each component
is written to a sibling temporary file and published atomically. Cancellation or
failure preserves the source and existing uncommitted outputs; previously
published components remain and are shown in the job result. The set of components
is deliberately not one transaction. Cancellation is checked between tensors
and before publication; loading/comparing/writing one large tensor may delay it.
Repair reuses the existing GGUF writers and their cooperative cancellation.

## Text-encoder workflow

Select **Model type ? Text encoder**, then choose GGUF or safetensors. Format
choices come from `TEXT_ENCODER_FORMAT_CHOICES`, not the diffusion registry.
F16 safetensors (`F16_ST` in the API) casts every tensor, including BF16 norms.
Native safetensors outputs retain genuine `model.*` keys and protect embedding,
position/projection and relative-attention tables using the existing encoder
architecture contract. Load them with native ComfyUI `CLIPLoader`; GGUF uses
`CLIPLoaderGGUF`.

GGUF auto-detects bundled base families. An optional original-base repo ID in
Advanced supplies tokenizer/config files for other families. The first run may
clone llama.cpp; K-quants use the existing plain llama-quantize builder (CMake
and C++ compiler required). The diffusion executable/settings do not apply.
Known incompatible combinations (including CLIP GGUF) are rejected before
external work. Known manual base overrides must agree with detected weights.
Unverified combinations are labeled as such; passing file conversion does not
establish ComfyUI render quality.

Safetensors estimates preserve encoder prefixes and protected tables. Encoder
GGUF size estimates are unavailable: the diffusion writer's assumptions do not
match llama.cpp. Encoder backends expose logs but no percentage callback, so
running jobs show **Working**, with an indeterminate accessible progress bar,
and completion shows 100%. Progress has no simulated timers or animations.

## Runtime and access contract

This is a local single-user workbench. Bind only to loopback. A random session
token is obtained from the same-origin `/api/config` endpoint and required for
filesystem, inspection, and job requests. Host validation and origin checks
reject unrelated websites. This is not a remote deployment/authentication model.

One conversion runs at a time to bound model RAM use. A second request returns
HTTP 409. Each job owns its cancellation event; stopping a job cooperatively
reaches the converter. Successful atomic publication wins a late cancellation,
so an existing result is never mislabeled as cancelled.

History contains the latest 20 jobs and 400 log lines per job, in process memory.
Restarting clears history and signals active jobs to cancel. It does not delete
successful output files. Keep the server running until a job is finished or
cancelled; forced process termination is not a graceful cancellation.

Estimates are payload estimates, not promises of final file size. GGUF's
existing estimator has format/architecture limitations; safetensors uses the
source-aware shared planning logic. Low or negative savings are shown explicitly.

## Design and motion

The design uses a charcoal workspace, a restrained pale-green action accent,
compact sidebar, numbered task sections and a separate output/status inspector.
The light theme uses warm neutral surfaces. Icons use one consistent Lucide set;
fonts use the local system stack without CDN requests.

Emil design engineering and Apple design/HIG principles guide hierarchy,
immediate feedback, progressive disclosure and accessibility. Animation
opportunity review accepted pointer press feedback (100 ms press / 160 ms
release, `cubic-bezier(0.23, 1, 0.32, 1)`, scale 0.97). Navigation, keyboard
actions, file rows, logs and numeric progress reject decorative motion because
users need stable, immediately readable information. Reduced motion removes
press movement; keyboard focus never scales. No motion dependency is needed.

## Validation

```bash
uv run python -m pytest --tb=short -q --basetemp .pytest-web-tmp -p no:cacheprovider
uv run python -m ruff check .
cd frontend
npm run build
```

The module invocation avoids the Windows uv script-trampoline error seen on
this machine. API tests exercise actual small GGUF/safetensors conversions,
inspection, overwrite/alias/format guards, token/origin/host checks, failed jobs
and concurrent-job/cancellation behavior. Synthetic models verify orchestration
and file writing; they do not constitute new ComfyUI image-quality evidence.

The stack supports Windows and Linux. This milestone is developed and runtime
tested on Windows; Linux execution, external llama-quantize availability and
GPU dependency installation still need testing on a Linux machine. No Linux
runtime success is claimed from cross-platform source code alone.

### Verified milestone results

On Windows, all 468 Python tests and Ruff pass, and TypeScript/Vite build
successfully. Chromium verifies a real synthetic FP8_MIXED conversion, file
selection, activity, format guide, both themes, 1440/768/390 px viewports,
Escape/focus restoration, reduced-motion mode and actual 200% input text scaling.
The second milestone also verifies an actual synthetic text-encoder F16
safetensors conversion through Chromium, plus FP8_MIXED/F16_ST writer behavior
through the API (original prefixes and embedding values). GGUF API dispatch and
cancellation are tested with a mocked encoder worker; existing encoder tests
cover its converter contract. No new end-to-end llama.cpp conversion or ComfyUI
render was performed for this UI migration. No browser page errors were observed.
CI also builds the frontend with Node 22.

The extraction/repair milestone additionally verifies real synthetic component
exports and reference comparison, diffusion extraction to a newly created models
root, pad-token shape/value repair, and 5D sidecar insertion through the API.
Regression checks cover cross-tool concurrency, cancellation, preflight conflicts,
source aliases and atomic component publication. Chromium exercises component
export/comparison and both GGUF repairs, including file browsing and mobile layout.
These are orchestration/file-format checks; no new ComfyUI render is claimed.

The Hugging Face milestone additionally verifies variant selection, pinned revision
propagation, server-only credentials, metadata preservation/conflict rejection,
overwrite/path guards, cross-tool concurrency and cancellation through API/unit
checks. The opt-in Chromium check actually downloaded and merged the public
`hf-internal-testing/tiny-random-bert` root checkpoint (520,212 download bytes),
validated its readable tensors and successful staging cleanup, and checked plan
invalidation, folder picking and desktop/mobile layouts without page errors.

The matrix milestone verifies the scoped Workbench projection of shared registries and
token/origin protection. Chromium checks search/empty states, category/evidence
filters, unsupported CLIP GGUF explanations and disabled handoff, keyboard F16_ST
handoff/focus, grouped GGUF Q4_K_M and diffusion INT8_MIXED mappings, both themes
and 1440/768/390 px layouts. These are UI/data-contract checks, not new renders.

The compact variant-table update also verifies centered two-line headers,
separate model-code lines, unique variant IDs/accessible descriptions, pending
filter separation and disabled handoffs, full/pruned Mistral evidence separation,
and automatic `z_image_turbo` profile selection. No new model render is claimed.

With the API already running, replay the browser check with:

```bash
uv run --with playwright playwright install chromium
uv run --with playwright python scripts/validate_workbench.py
# Optional network check: downloads a public 520 KB test checkpoint.
uv run --with playwright python scripts/validate_workbench.py --hf-live
```

Screenshots and owned synthetic fixtures are stored in the ignored
`.pytest-workbench-browser-tmp` directory. Relative font sizes honor text scaling;
coarse pointers receive at least 44 px button/summary targets. This is focused
browser verification, not a complete screen-reader or assistive-technology audit.

## Next milestones

1. Accessibility audit, release packaging and launcher integration.
2. Linux runtime verification before replacing the classic launcher by default.

References: [Vite backend integration](https://vite.dev/guide/backend-integration.html),
[FastAPI CORS/origin model](https://fastapi.tiangolo.com/tutorial/cors/),
[React effect cleanup](https://react.dev/reference/react/useEffect).

## Krea GGUF adapter

**Inspect & estimate** exposes Krea-specific non-K formats without changing the
requested format. Choose one explicitly; unsupported prior selections remain
visible as disabled placeholders and cannot be submitted. The pinned streaming
backend runs in a disposable process, preserves prior outputs on failure/cancel,
and requires no external llama-quantize. Size estimates are unavailable.
The loader requirement and scoped Q4_0 drift evidence remain visible
after changing precision; other checkpoints and levels remain untested. See [Krea adapter details](krea2-backend-preparation.md).

## Drive and folder navigation

The shared native file dialog has a **Drive or location** select, grouped into
**Places** (Home, existing Downloads/Documents) and **Drives**. Windows drive
letters are enumerated through GetLogicalDrives without probing empty disks or
network shares. Linux lists `/` and directories under common mount locations.
Unavailable locations report a normal browsing error; the last successful folder
remains available. Lists refresh when opening the dialog. Both source selection
and destination selection share these shortcuts, keyboard navigation and focus
handling. The parent button is disabled at a root; direct path entry remains
available for arbitrary directories and UNC paths.
Choosing an output folder preserves the resolved path verbatim, including drive
roots such as `I:\`, without appending mixed or duplicate separators. Existing
folders are recognized by the output resolvers without a trailing slash.

`GET /api/locations` requires the same session/origin protection as `/api/files`.
Browser checks navigate to a real drive root and Home, then select a model using
the existing folder list. Windows runtime is verified; Linux enumeration has
not yet been exercised on a Linux machine.
