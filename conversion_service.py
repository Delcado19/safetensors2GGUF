"""Frontend-independent output resolution and GGUF conversion pipeline."""
from __future__ import annotations

import queue
import threading
import uuid
from time import perf_counter
from pathlib import Path

from convert import convert_file, load_state_dict
from models.architectures import detect_arch
from conversion_io import validate_output
from fix_5d_tensors import fix_5d_tensors as _fix_5d
from fix_pad_tokens import fix_pad_tokens as _fix_pad
from quantize import LLAMA_QUANT_KEYS, PYTHON_PRECISIONS, run_quantize
from text_encoder_convert import TEXT_ENCODER_SAFETENSORS_FORMATS
from safetensors_quant import filename_suffix_for

GUI_TENSOR_LOG_EVERY = 25

def _strip_model_suffix(p: str | Path) -> Path:
    stem = Path(p)
    while stem.suffix in {".safetensors", ".ckpt", ".pt", ".bin", ".pth", ".gguf"}:
        stem = stem.with_suffix("")
    return stem


def _auto_dst(src: str) -> str:
    if not src or not src.strip():
        return ""
    return str(_strip_model_suffix(src.strip())) + "-{ftype}.gguf"


def _resolve_dst(src: str, dst: str | None, quant_key: str) -> str | None:
    """Resolve the user-supplied output path to a concrete file path.

    Rules (in order):
      - Empty / None  → return None  (convert_file auto-generates next to source)
      - Ends with / or backslash, or is an existing directory
                      → append  <model_stem>-<quant_key>.gguf  to that directory
      - Contains {ftype}
                      → replace {ftype} with quant_key
      - Otherwise     → use as-is (caller supplied a full file path)
    """
    if not dst:
        return None
    dst = dst.strip()
    if not dst:
        return None

    if dst.endswith(("/", "\\")) or Path(dst).is_dir():
        stem = _strip_model_suffix(src)
        return str(Path(dst) / f"{stem.name}-{quant_key}.gguf")

    if "{ftype}" in dst:
        return dst.replace("{ftype}", quant_key)

    return dst


def _resolve_dst_st(src: str, dst: str | None, target_key: str) -> str | None:
    """Resolve the user-supplied Safetensors output path; mirrors _resolve_dst.

    The filename suffix comes from filename_suffix_for(), not target_key
    directly, so e.g. FP8 files are named with the external
    "fp8_e4m3fn_scaled" convention a Civitai/ComfyUI user would recognize —
    see safetensors_quant.py's _FILENAME_SUFFIX comment.
    """
    if not dst:
        return None
    dst = dst.strip()
    if not dst:
        return None
    suffix = filename_suffix_for(target_key)

    if dst.endswith(("/", "\\")) or Path(dst).is_dir():
        stem = _strip_model_suffix(src)
        return str(Path(dst) / f"{stem.name}-{suffix}.safetensors")

    if "{ftype}" in dst:
        return dst.replace("{ftype}", suffix)

    return dst


def validate_gguf_backend(src, quant_key, backend='native', *, executable='', threads=0):
    """Reject unsupported explicit backend requests before expensive preparation.

    Python aliases remain FLUX-only; compiled_diffusion accepts supported image
    architectures and K presets; it never silently retries native after conversion failure.
    """
    if backend not in {'native', 'python_flux', 'python_flux_q6', 'compiled_flux', 'compiled_diffusion'}:
        raise ValueError('Unknown GGUF backend')
    if backend == 'native':
        return
    # Preserve the existing Q6-only API identifier for old clients.
    allowed = (('Q2_K', 'Q3_K_M', 'Q4_K_S', 'Q4_K_M', 'Q5_K_M', 'Q6_K') if backend in {'compiled_flux', 'compiled_diffusion'} else
               ('Q6_K',) if backend == 'python_flux_q6' else ('Q6_K', 'Q5_K_M'))
    if quant_key not in allowed or Path(src).suffix.lower() != '.safetensors':
        raise ValueError('Selected backend requires safetensors and a supported preset')
    if executable or threads:
        raise ValueError('Executable and thread settings apply only to the native GGUF backend')
    arch = detect_arch(load_state_dict(src)).arch
    if backend == 'compiled_diffusion':
        from compiled_diffusion import PROTECTED
        from extended_backend import EXTENDED_ARCHES
        if arch in EXTENDED_ARCHES or arch in ('krea2', 'ernie_image'):
            return
        if arch not in PROTECTED:
            raise ValueError('Bundled diffusion does not support this architecture; use its available dedicated format adapter')
        return
    if arch != 'flux':
        raise ValueError('FLUX backend supports FLUX only')


def _pipeline_k_backend(src, final_dst, keep_intermediate, overwrite, cancel_event, log, progress, quant_key, backend='python_flux'):
    """Reuse model preparation and atomic K writing with optional bundled block math."""
    from scripts.requantize_flux_q6 import requantize

    phase_started = perf_counter()
    kernel = None
    if backend in {'compiled_flux', 'compiled_diffusion'}:
        from scripts.compiled_kernel_package import load_package, verify_package, _platform
        host = _platform()
        package = Path(__file__).resolve().parent / 'third_party' / 'cpu-kernels' / (
            host['system'] + '-' + host['machine'])
        if not package.is_dir():
            raise ValueError('No bundled CPU kernel for this platform; install a supported distribution')
        # Verify shipped bytes and native goldens before preparing any model weights.
        manifest = verify_package(package)
        for name in ('kernel.json', *manifest['files']):
            validate_output(package / name, final_dst, overwrite)
        kernel, _ = load_package(package)
        log('INFO: Using verified bundled CPU kernel; no compiler or downloads required')

    log(f'INFO: Kernel verification/self-tests: {perf_counter() - phase_started:.3f} s')
    label = 'bundled CPU FLUX' if kernel is not None else 'experimental Python FLUX'
    if backend == 'compiled_diffusion':
        from compiled_diffusion import convert_diffusion
        return convert_diffusion(src, final_dst, quant_key, kernel,
                                 keep_intermediate=keep_intermediate, overwrite=overwrite,
                                 cancel_event=cancel_event, on_log=log,
                                 on_progress=lambda index, total, key: progress(0.95 * index / total if total else 0, key))
    if kernel is not None and not keep_intermediate:
        from functools import partial
        from compiled_flux_writer import CompiledFluxWriter
        log(f'INFO: Preparing and quantizing directly to {quant_key}; only final payloads are spooled')
        convert_file(
            src, final_dst, interact=False, overwrite=overwrite,
            target_quant=PYTHON_PRECISIONS['F16'][0], apply_unsqueeze=False,
            cancel_event=cancel_event, on_log=log, log_tensor_every=GUI_TENSOR_LOG_EVERY,
            on_progress=lambda index, total, key: progress(0.95 * index / total if total else 0, key),
            writer_factory=partial(CompiledFluxWriter, kernel=kernel, preset=quant_key,
                                   source=src, cancel_event=cancel_event, on_log=log))
        return final_dst
    intermediate = Path(final_dst).parent / f'{_strip_model_suffix(src).name}-F16-tmp-{uuid.uuid4().hex}.gguf'
    try:
        log(f'INFO:  [1/2] Preparing F16 GGUF for {label} {quant_key}')
        phase_started = perf_counter()
        _, arch = convert_file(
            src, str(intermediate), interact=False, overwrite=False,
            target_quant=PYTHON_PRECISIONS['F16'][0], apply_unsqueeze=False,
            cancel_event=cancel_event, on_log=log, log_tensor_every=GUI_TENSOR_LOG_EVERY,
            on_progress=lambda index, total, key: progress(
                0.45 * index / total if total else 0, f'[1/2] {key}'))
        log(f'INFO: F16 preparation/write: {perf_counter() - phase_started:.3f} s')
        # Prepared architecture must still agree; no sidecar/rank repairs are implemented here.
        if arch.arch != 'flux' or getattr(arch, '_nd_tensors', None) or getattr(arch, 'keys_unsqueeze', None):
            raise ValueError('FLUX backend requires canonical FLUX tensors without sidecar/pad repairs')
        log(f'INFO:  [2/2] Quantizing with {label} {quant_key}; native fallback is disabled')
        result = requantize(intermediate, final_dst, overwrite=overwrite, cancel_event=cancel_event, preset=quant_key, compiled_kernel=kernel, max_output_bytes=Path(src).stat().st_size,
                   on_progress=lambda index, total, key: progress(
                       0.45 + 0.5 * index / total if total else 0.45, f'[2/2] {key}; readback follows'))
        for phase, seconds in result['timings'].items():
            log(f'INFO: FLUX {phase}: {seconds:.3f} s')
        return final_dst
    finally:
        # Keep the user's requested intermediate, otherwise clean up failures as well as success.
        if not keep_intermediate:
            try:
                intermediate.unlink(missing_ok=True)
            except OSError as exc:
                log(f'WARNING: Could not remove intermediate {intermediate}: {exc}')


def _pipeline(
    src: str,
    dst: str,
    quant_key: str,
    exe_path: str,
    nthreads: int | float | None,
    keep_intermediate: bool,
    overwrite: bool,
    q: queue.Queue,
    cancel_event: threading.Event | None = None,
    gguf_backend: str = 'native',
) -> str:
    """Full conversion pipeline; writes progress/log events to q.

    Single-step (Python types): safetensors → GGUF
    Two-step (K-quants):        safetensors → F16 GGUF → quantized GGUF
    Optional third step:        auto-run fix_5d when a side-car file exists
    gguf_backend selects native (default), Python FLUX, or bundled compiled diffusion.
    """
    def _log(msg: str) -> None:
        q.put(("log", msg))

    def _frac(frac: float, desc: str) -> None:
        q.put(("progress_frac", max(0.0, min(1.0, frac)), desc))

    _frac(0.0, 'Inspecting source model for GGUF export')
    src = src.strip()
    dst_raw = dst.strip() if dst else ""
    exe = exe_path.strip() or None
    nthreads = int(nthreads or 0) or None

    # Check the final output before doing expensive work; honor the GUI checkbox.
    final_dst = _resolve_dst(src, dst_raw, quant_key) or str(_strip_model_suffix(src)) + f"-{quant_key}.gguf"
    validate_output(src, final_dst, overwrite)
    if Path(src).suffix.lower() == '.safetensors':
        from extended_backend import EXTENDED_ARCHES, convert_extended
        extended_arch = detect_arch(load_state_dict(src)).arch
        if extended_arch == 'ernie_image':
            if exe or nthreads or keep_intermediate or gguf_backend not in ('native', 'compiled_diffusion'):
                raise ValueError('Original-key ERNIE export does not use external quantizer overrides')
            from original_text_gguf import export_original_text
            return export_original_text(src, final_dst, extended_arch, quant_key,
                                        overwrite=overwrite, cancel_event=cancel_event, on_log=_log,
                                        on_progress=_frac)
        if extended_arch in EXTENDED_ARCHES or (extended_arch == 'krea2' and quant_key not in ('F16', 'BF16', 'Q8_0', 'Q5_1', 'Q5_0', 'Q4_1', 'Q4_0')):
            if exe or nthreads or keep_intermediate or gguf_backend not in ('native', 'compiled_diffusion'):
                raise ValueError('Extended architecture uses its pinned CPU adapter without native overrides or intermediate retention')
            return convert_extended(src, final_dst, quant_key, arch=extended_arch, overwrite=overwrite,
                                    cancel_event=cancel_event, on_log=_log,
                                    on_progress=lambda index, total, phase: _frac(index / total if total else 0, phase))
    validate_gguf_backend(src, quant_key, gguf_backend, executable=exe or '', threads=nthreads)
    if gguf_backend != 'native':
        return _pipeline_k_backend(src, final_dst, keep_intermediate, overwrite, cancel_event, _log, _frac, quant_key, gguf_backend)
    # Safetensors detection reads headers; do not load eager .ckpt sources twice.
    if Path(src).suffix == '.safetensors' and detect_arch(load_state_dict(src)).arch == 'krea2':
        from krea_backend import convert_krea
        return convert_krea(src, final_dst, quant_key, overwrite=overwrite,
                            cancel_event=cancel_event, on_log=_log,
                            on_progress=lambda index, total, phase: _frac(
                                index / total if total else 0, f'{phase}: {index}/{total}'))
    is_kquant = quant_key in LLAMA_QUANT_KEYS
    # Total-step count for k-quants is 2 normally, 3 if a 5D side-car exists.
    # We only know needs_fix after step 1, so step 1 shows "1/2+" as a hint.
    step1_scale = 0.45 if is_kquant else 1.0
    step1_label = "[1/2+]" if is_kquant else "[1/1]"

    # ── Step 1: Python conversion ────────────────────────────────────────────
    _log(f"INFO:  {step1_label} Converting to {'F16 GGUF…' if is_kquant else quant_key + ' GGUF…'}")

    if is_kquant:
        target_qt, _ = PYTHON_PRECISIONS["F16"]
        # Unique intermediate and side-car names isolate concurrent conversions.
        intermediate = str(Path(final_dst).parent / (
            _strip_model_suffix(src).name + f"-F16-tmp-{uuid.uuid4().hex}.gguf"
        ))
        step1_dst: str | None = intermediate
    else:
        target_qt, _ = PYTHON_PRECISIONS[quant_key]
        intermediate = None
        step1_dst = final_dst

    def _prog1(idx, total, key):
        _frac((idx / total * step1_scale) if total else 0.0, f"{step1_label} Tensor {idx}/{total}")

    _, arch = convert_file(
        src, step1_dst,
        interact=False, overwrite=False if is_kquant else overwrite,
        on_progress=_prog1, on_log=_log,
        target_quant=target_qt, cancel_event=cancel_event,
        log_tensor_every=GUI_TENSOR_LOG_EVERY,
        apply_unsqueeze=not is_kquant,
    )

    if is_kquant and getattr(arch, "shape_fix", False):
        _log(
            "WARNING: SD1/SDXL model uses tensor reshaping (shape_fix). "
            "llama-quantize may not handle this correctly — verify the output."
        )

    if not is_kquant:
        fix_path = Path(arch.fix_path)
        if getattr(arch, "_nd_tensors", None):
            _log(
                f"INFO:  5D tensor side-car found: {fix_path}. "
                "Use the 'Fix 5D Tensors' tab to insert them after llama-quantize."
            )
        return final_dst

    # ── Step 2: llama-quantize ───────────────────────────────────────────────
    fix_path = Path(arch.fix_path)
    needs_fix = bool(getattr(arch, "_nd_tensors", None))
    # llama-quantize collapses [1, D] pad token shapes back to [D]; re-apply fix afterwards
    needs_pad_fix = bool(getattr(arch, 'keys_unsqueeze', None))
    total_steps = 2 + (1 if needs_fix else 0) + (1 if needs_pad_fix else 0)
    step2_end = 0.85 if needs_fix or needs_pad_fix else 0.95
    if needs_fix:
        fixed_dst = str(Path(final_dst).with_suffix("")) + "-fixed.gguf"
        validate_output(final_dst, fixed_dst, overwrite)

    _log(f"INFO:  [2/{total_steps}] Quantizing to {quant_key} via llama-quantize…")

    def _prog2(idx, total, key):
        _frac(0.45 + (idx / total * (step2_end - 0.45)) if total else 0.45, f"[2/{total_steps}] {idx}/{total}")

    try:
        run_quantize(
            intermediate, final_dst, quant_key,
            exe=exe, on_progress=_prog2, on_log=_log,
            nthreads=nthreads, cancel_event=cancel_event, overwrite=overwrite,
            max_output_bytes=Path(src).stat().st_size,
            additional_paths=(fix_path,) if needs_fix else (),
        )
    except BaseException:
        # A rejected quantized result must not strand this job's float companion.
        if needs_fix and not keep_intermediate:
            try:
                fix_path.unlink(missing_ok=True)
            except OSError as exc:
                _log(f"WARNING: Could not remove intermediate companion {fix_path}: {exc}")
        raise
    finally:
        # Size rejection must not strand a potentially huge F16 staging file.
        if not keep_intermediate and intermediate:
            try:
                Path(intermediate).unlink()
                _log(f"INFO:  Removed intermediate: {intermediate}")
            except OSError as exc:
                _log(f"WARNING: Could not remove intermediate {intermediate}: {exc}")

    result_path = final_dst
    current_step = 3

    # ── Step 3 (optional): fix 5D tensors ───────────────────────────────────
    if needs_fix:
        step3_end = 0.92 if needs_pad_fix else 1.0
        _log(f"INFO:  [{current_step}/{total_steps}] Auto-fixing 5D tensors from {fix_path}…")
        fixed_dst = str(Path(result_path).with_suffix("")) + "-fixed.gguf"

        def _prog3(idx, total, key):
            _frac(step2_end + (idx / total * (step3_end - step2_end)) if total else step2_end,
                  f"[{current_step}/{total_steps}] Tensor {idx}/{total}")

        _fix_5d(result_path, fixed_dst, fix_path=str(fix_path), overwrite=overwrite, on_progress=_prog3, on_log=_log, cancel_event=cancel_event,
                max_output_bytes=Path(src).stat().st_size)
        _log(f"INFO:  5D tensors inserted → {fixed_dst}")
        result_path = fixed_dst
        current_step += 1

    # ── Step N (optional): re-fix pad token shapes collapsed by llama-quantize
    if needs_pad_fix:
        _log(f"INFO:  [{current_step}/{total_steps}] Re-fixing pad token shapes ([1, D] collapsed by llama-quantize)…")
        padfix_tmp = result_path + ".padfix.tmp"
        _fix_pad(result_path, padfix_tmp, overwrite=True, on_log=_log, cancel_event=cancel_event,
                 max_output_bytes=Path(src).stat().st_size)
        Path(padfix_tmp).replace(Path(result_path))

    return result_path


def _resolve_dst_te(src: str, dst: str | None, format_key: str) -> str | None:
    """Resolve the user-supplied Text Encoder output path; mirrors _resolve_dst_st.

    Unlike the GGUF/Safetensors tabs, this tab's format dropdown mixes GGUF
    outtypes/K-quants and safetensors-quant formats, so the extension isn't
    fixed the way it is for those two -- picked here from
    TEXT_ENCODER_SAFETENSORS_FORMATS instead. Without this resolution step, a
    bare directory path (typed by hand, no browse dialog previously existed
    to produce a full file path -- see browse_and_set_dst_te) got passed
    straight through to convert_text_encoder_any()/llama-quantize, which
    can't open a directory as an output file (confirmed 2026-08-18: aura_t5
    K-quant conversion failed with a bare "ios_base::failbit set: iostream
    stream error" instead of a clear message).
    """
    if not dst:
        return None
    dst = dst.strip()
    if not dst:
        return None

    ext = ".safetensors" if format_key in TEXT_ENCODER_SAFETENSORS_FORMATS else ".gguf"
    suffix = filename_suffix_for(format_key)

    if dst.endswith(("/", "\\")) or Path(dst).is_dir():
        stem = _strip_model_suffix(src)
        return str(Path(dst) / f"{stem.name}-{suffix}{ext}")

    if "{ftype}" in dst:
        resolved = dst.replace("{ftype}", suffix)
        if not resolved.endswith((".gguf", ".safetensors")):
            resolved += ext
        return resolved

    return dst
