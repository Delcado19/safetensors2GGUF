# Quantized output size policy

Quantized Safetensors and GGUF conversions reject a completed output when its
actual file size exceeds the original input checkpoint's size. Equality is
allowed; it is not evidence of a saving. Estimates and nominal bit width do not
override this publication check. There is no automatic retry at lower precision.

## Publication and staging

`conversion_io.atomic_output` checks its optional byte cap before replacing or
linking the completed temporary file into the destination. An oversized result
raises a size error, removes the temporary file and preserves an existing output.
Required 5D tensor companions count toward the direct GGUF model's total size;
the owning writer removes its new companion if final publication is rejected.

The cap is applied by the Safetensors writer, direct GGUF writer, original-key
text/VL/ERNIE writer, Krea/extended adapters, bundled diffusion writer and native
or Python/compiled requantizers. Text and diffusion pipelines carry the original
checkpoint cap through their F16 staging and automatic 5D/pad-token repairs.
The original cap is authoritative even when the float intermediate is smaller;
its size must not introduce a second, stricter rejection threshold.
Native quantization failures also clean the F16 staging file unless the user
explicitly requested intermediate retention; cleanup failures are logged.

Explicit F32/F16/BF16 conversion/preparation can grow a file. This is required to
reconstruct packed sources and prepare quantizer inputs; these float files are
not claimed as shrinking quantized results. Downloads, component extraction and
tokenizer repair are not quantization and do not inherit this size policy.
Standalone GGUF repairs can receive an original-checkpoint cap from the pipeline;
they do not guess an unavailable original source size.

## Validation

The focused policy run passes 130 tests, including real tiny Safetensors and
original-key GGUF overhead rejection, existing-output preservation, equal/smaller
boundary cases, original-versus-intermediate caps, staging cleanup and required
5D companion accounting. Other conversion fixtures retain their precision/scale
checks using sources that can actually shrink. Mock native subprocess tests now
provide real source files for the size comparison.

Two additional regressions exposed an initially overstrict comparison against
the smaller of the original and the float intermediate. The corrected original
cap passes both cases and all 160 neighboring I/O/quantizer tests. The earlier
full suite passed 1136 tests before this correction; it is not the final-code
suite result. Its logs and the failing boundary reproductions are retained.

New measurements retain the previous reports unchanged:

- `data/compiled-diffusion-size-guard-requalification-2026-12-08.json`:
  all 66 schematic application conversions match the pinned native quantizer.
- `data/bundled-text-size-guard-requalification-2026-12-08.json`:
  a fresh one-layer Qwen3 fixture runs through the actual shipped exporter and
  quantizer, before/after this change. All 14 tensor types/shapes/payloads match;
  metadata matches except the temporary-directory-derived display name.

The old synthetic text models had been cleaned up, so the new text comparison
uses a newly generated fixture against the pre-change HEAD text/quantize modules.
It does not claim to recreate the historical fixture's exact payloads. Its first
test logger failed on the Windows console code page; the UTF-8 retry and logs
are retained. Intermediate qualification reports from before companion-size
accounting are preserved under the final text test directory on I:.

The final focused I/O/quantizer/provenance gate passes 193 tests, and Ruff passes.
A full 1138-test gate passed before the final native-companion extension and LF
normalization. The extension adds companion accounting before native quantizer
publication plus owned-companion cleanup on failure; a dedicated file regression
and the final focused gate cover it. The entire suite was not rerun after that
last extension. LF normalization preserves Python ASTs and `.gitattributes`
keeps qualification hashes stable across checkouts. Native/text byte parity was
measured again on the final sources. See
`data/output-size-guard-validation-2026-12-08.json` for the gate boundaries.

No new large installed checkpoint conversion or GPU render is needed to exercise
a file-publication guard; these checks make no new inference/quality/VRAM claim.
Test artifacts/logs are under `I:\safetensors2GGUF\tests\size-guard-*` and
`I:\safetensors2GGUF\build\size-guard-*.log`.
