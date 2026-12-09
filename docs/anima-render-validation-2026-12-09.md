# Anima render validation — 2026-12-09

The two comparisons used the same saved Anima workflow and samplers (seed
558045531390184, 832×1216, 20 Euler ancestral/simple steps, CFG 4, denoise 1).
Three saved LoRAs remained active: Anima Classica and Fezat1 at 0.50 each,
and The Look Anima3-800 at 0.80. Exact workflow, source and artifact hashes,
and model file sizes are in [the evidence record](../data/anima-render-validation-2026-12-09.json).

## Diffusion model

DaSiWa-ANIMA-ObsidianArchives-v2 BF16 was the reference, with the original
Josiefied Qwen3 0.6B encoder from the saved graph. The user approved F16,
F16_MIXED, FP8, FP8_MIXED, INT8, INT8_MIXED and GGUF Q4_K_M. The FP8 image
changed hair color and style, and the Q4_K_M image's shirt color changed.
GGUF used UnetLoaderGGUF; Safetensors used UNETLoader. Q4_K_M was the only
GGUF precision in the comparison.

The user rejected INT4_CONVROT_MIXED, NVFP4 and NVFP4_MIXED because details
looked soft and unfinished. Plain NVFP4 initially failed to load when the
packed adapter embedding halved its last dimension. The NVFP4-only F16
fallback for this embedding fixed loading. The corrected file still failed
visual review. Two separate NVFP4 Mixed reruns protected either block 0 or the
six block 1 AdaLN modulation weights in BF16. Neither restored sharpness.
The published CyberRealistic Anima V8 NVFP4 file also looked rough relative to
its own BF16 version in this workflow. The underlying visual cause was not
isolated.

## Text encoder

DaSiWa Anima stayed in BF16 while Qwen3-0.6B-Base BF16 and its eight
Safetensors exports (F16, FP8, FP8_MIXED, INT8, INT8_MIXED,
INT4_CONVROT_MIXED, NVFP4, NVFP4_MIXED) used native CLIPLoader. Q4_K_M used
CLIPLoaderGGUF. The user approved all ten renders. Q4_K_M used the local
source weights, bundled tools and public configuration/tokenizer from
Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`.

F16_MIXED was blocked by the size guard before publication. Source and
planned export both had a 1,192,099,840-byte tensor payload. The planned
header including its length field grew from 35,256 to 37,768 bytes.
F16 was allowed as a precision cast and did not provide storage savings.

These are checkpoint- and workflow-specific visual results. Model size is
the storage metric. No inference-memory measurement was used.
