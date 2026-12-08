# Ministral-3-3B native INT8 resource validation

For the later three-seed comparison with **both ERNIE diffusion and Ministral
quantized together**, see [the joint image comparison](ernie-combined-image-comparison.md).
The isolated text-encoder measurements below retain their original scope.

On 2026-12-07, the existing `convert_text_encoder_to_safetensors` API exported
the installed ERNIE Ministral-3-3B encoder as `INT8_MIXED`. The ordinary installed
ComfyUI CLIP loader, type `flux2`, loaded it and completed an ERNIE image render.
No custom companion loader, package installation or product code change was
needed. This is one checkpoint on Windows, RTX 5080, PyTorch 2.9.1+cu130.

## Measured result

| Measure | Original | INT8_MIXED | Reduction |
| --- | ---: | ---: | ---: |
| Encoder file | 6,863,603,973 bytes | 3,840,652,869 bytes | 44.04% |
| Encoder peak allocated CUDA memory | 6.508 GiB | 3.769 GiB | 42.09% |
| Encoder peak reserved CUDA memory | 7,079,985,152 bytes | 4,135,583,744 bytes | 41.59% |
| Process peak working set at encoder phase | 13.737 GiB | 5.056 GiB | 63.19% |
| Subsequent diffusion/decode peak allocated CUDA memory | 13.401 GiB | 13.401 GiB | 0% |

Encoder measurements include loading and three identical prompt encodes in a
fresh process for each format, after CUDA initialization and peak-stat reset.
CUDA work is synchronized at measurement boundaries. Allocated and reserved
peaks use PyTorch's counters, following its [2.9.1 CUDA memory documentation](https://github.com/pytorch/pytorch/blob/v2.9.1/docs/source/notes/cuda.rst).
Process working-set peaks come from Windows process counters through the
installed psutil. They include interpreter/import/load overhead and are not
system-wide RAM consumption. No other GPU processes were terminated.

The large unchanged diffusion model determines the tested workflow's overall
VRAM peak. Shrinking the smaller encoder reduces memory in its own phase; it
does not make the entire workflow's peak smaller in this test. Two warm encoding
durations per process are recorded for transparency, not a throughput claim.

## Compact storage and compute policy

The file retains all 237 source tensor names and logical shapes. It stores 182
weight matrices as INT8 with scale sidecars, for 419 output entries. The Tekken
blob is byte-identical and passes the existing structural check. Fifty-four
unquantized tensors retain dtype and values. The existing shape-critical
embedding fallback changes its storage from BF16 to F16; its output values
match that advertised cast. The source file's SHA256 remains unchanged.

Forward hooks confirm execution on `cuda:0` for every INT8 weight module and
assert its resident `_qdata` remains INT8. ComfyUI selects
`full_precision_matrix_mult` for all 182 modules: matrix multiplication uses
full precision with transient weight dequantization. The compact model is not
fully expanded into resident floating-point weights. The measured memory
reduction establishes the benefit; no native INT8 kernel speedup is claimed.
This differs from the original-key companion loader's complete CPU
reconstruction and does not qualify that loader for VRAM savings.

The first probe additionally required native INT8 compute kernels and stopped
on this full-precision compute policy before producing an INT8 render. That
extra condition exceeded the requested file/VRAM criteria. The corrected probe
preserves ComfyUI's compute policy, records it, and retains the compact-weight,
actual-memory, finite-output and complete-render assertions. Its successful
results and the earlier failed JSON/log are both preserved. ComfyUI's
text-encoder full-precision compute flag was not changed to obtain the passing
result.

## Render comparison

Both runs use unchanged BigLoveEryn1 BF16 diffusion weights and Flux2 VAE,
the approved motel-doorway prompt, seed 20261015, 9 Euler/Simple steps, CFG 1,
768x1024 and no LoRA. Text conditioning, sampled latents and decoded pixels
are finite; output dimensions are checked and no missing/unexpected weights
are reported. The original and INT8 images were inspected directly: face,
expression, pose and clothing remain close; sign lettering and background
details change. One pair does not establish general quality equality.

## Artifacts and publication checks

- Model: `I:\safetensors2GGUF\conversions\ministral-3-3b-INT8_MIXED-2026-12-07.safetensors`
- Model SHA256: `f478b96976bfa1fd6c9cf0afaec9b819c9834ddbc69d381e119aa2711b16a407`
- Images: `original.png` and `int8-storage.png` under
  `I:\safetensors2GGUF\tests\ministral-shrink-2026-12-07`
- Full evidence: `data/ministral-int8-resource-validation-2026-12-07.json`
- Local repeat scripts: `convert_ministral.py`, `measure_and_render.py` and
  `measure_and_render_storage.py` in the same I: test directory.

The outer export transaction checks actual file size, complete source key/shape
retention, expected unquantized values, and tokenizer integrity before atomic
publication. It refuses to publish a file as large as or larger than the source.
Only its owned scratch path is passed to the existing writer with overwrite
enabled. An initial call omitted that scratch overwrite permission and stopped
before encoding. No user output was overwritten.

This guard applies to this artifact's export script; the generic application's
existing size-warning behavior has not been replaced by a global rejection
policy. The new model remains on I: and was not installed into the normal model
selector. Installed model files, ComfyUI code, user workflows and packages are
unchanged. No full regression suite was rerun because product code is unchanged;
the actual conversion and two complete native inference runs provide the scoped
behavioral proof. Additional seeds, quantization levels, LoRA, forced offload,
clean-machine and non-Windows use remain unqualified.
