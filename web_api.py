"""Loopback-only React workbench API; one model job runs at a time.

Jobs are process-local. Restarting cancels cooperative workers and clears history.
The browser receives a session token from the same-origin config endpoint; every
filesystem/job request requires it, preventing unrelated sites from using this
local service as a filesystem API. Hugging Face downloads are explicitly started
by the user; model files are never uploaded.
"""
from __future__ import annotations

import argparse
import gc
import logging
import os
import re
import secrets
import threading
import time
import uuid
from dataclasses import asdict
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from conversion_service import _pipeline, _resolve_dst_st, _strip_model_suffix, validate_gguf_backend
from convert import ConversionCancelled, load_state_dict
from conversion_io import validate_output
from civitai_credentials import CivitaiCredentials, CredentialError
from civitai_download import CivitaiError, download_model, inspect_version, parse_source
from krea_backend import KREA_CHOICES, LOADER_NOTE, validate_krea_request
from extended_backend import EXTENDED_ARCHES, CHOICES as EXTENDED_CHOICES, NOTE as EXTENDED_NOTE, validate_request as validate_extended_request
from convert_safetensors import convert_to_safetensors
from component_extract import analyze_components, default_output_root, extract_components
from fix_pad_tokens import fix_pad_tokens
from fix_5d_tensors import fix_5d_tensors
from hf_download import download_repo_as_single_safetensors, inspect_repo, _hub_token, _validate_relative_path
from tokenizer_check import check_tokenizer, repair_tokenizer, repair_runtime_tokenizer
from huggingface_hub import get_token
from huggingface_hub.utils import validate_repo_id
from models.architectures import detect_arch
from model_support import SUPPORT_BAD, text_encoder_support_level, text_encoder_support_reason
from model_support import build_workbench_support_tables
from quantize import ALL_QUANT_CHOICES, LLAMA_QUANT_KEYS, estimate_output_size, find_exe
from safetensors_quant import SAFETENSORS_DTYPE_CHOICES, filename_suffix_for, safetensors_output_size_breakdown
from text_encoder_convert import (
    TEXT_ENCODER_FORMAT_CHOICES, TEXT_ENCODER_SAFETENSORS_FORMATS,
    _TEXT_ENCODER_SAFETENSORS_TARGET_KEY,
    _VENDORED_REPOS, convert_text_encoder_any, detect_text_encoder_family,
    text_encoder_safetensors_arch,
)

MODEL_SUFFIXES = {'.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.gguf'}
DIST = Path(__file__).parent / 'frontend' / 'dist'


def filesystem_locations():
    """List navigation shortcuts without probing disk/network contents on Windows."""
    locations = [{'label': 'Home', 'path': str(Path.home()), 'group': 'Places'}]
    for name in ('Downloads', 'Documents'):
        folder = Path.home() / name
        if folder.is_dir():
            locations.append({'label': name, 'path': str(folder), 'group': 'Places'})
    if os.name == 'nt':
        import ctypes
        # GetLogicalDrives enumerates drive letters without blocking on an
        # unavailable network share or empty removable disk. Browsing reports errors.
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        for index in range(26):
            if mask & (1 << index):
                root = chr(ord('A') + index) + ':\\'
                locations.append({'label': root, 'path': root, 'group': 'Drives'})
    else:
        locations.append({'label': 'Filesystem /', 'path': '/', 'group': 'Drives'})
        for parent in (Path('/mnt'), Path('/media') / Path.home().name,
                       Path('/run/media') / Path.home().name):
            try:
                locations.extend({'label': child.name, 'path': str(child), 'group': 'Drives'}
                                 for child in sorted(parent.iterdir()) if child.is_dir())
            except OSError:
                continue
    return locations


class ConversionRequest(BaseModel):
    """Local conversion parameters; native is default, Python FLUX Q6_K is explicit."""

    model_config = ConfigDict(extra='forbid')
    model_kind: Literal['diffusion', 'text_encoder'] = 'diffusion'
    base_repo_id: str = Field(default='', max_length=256)
    source: str = Field(min_length=1, max_length=4096)
    destination: str = Field(default='', max_length=4096)
    container: Literal['gguf', 'safetensors'] = 'gguf'
    format: str = 'Q4_K_M'
    precision_profile: Literal['auto', 'conservative', 'qwen_edit_2511', 'z_image_turbo'] = 'auto'
    overwrite: bool = False
    keep_intermediate: bool = False
    gguf_backend: Literal['native', 'python_flux', 'python_flux_q6', 'compiled_flux', 'compiled_diffusion'] = 'native'
    threads: int = Field(default=0, ge=0, le=1024)
    executable: str = Field(default='', max_length=4096)


class Job:
    """Locked snapshot of a cooperative conversion, tool or download worker."""

    def __init__(self, parameters: ConversionRequest | ToolRequest | DownloadRequest | CivitaiDownloadRequest, credentials=None):
        self.id = uuid.uuid4().hex
        self.parameters = parameters
        self.credentials = credentials
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.logs = deque(maxlen=400)
        self.status = 'queued'
        self.progress = 0.0
        self.phase = 'Preparing job'
        self.output = ''
        self.error = ''
        self.started = time.time()
        self.finished = None
        self.thread = None
        self.outputs = []
        self.result = None
        self.tokenizer = None

    def snapshot(self):
        """Return a JSON-ready, internally consistent state."""
        with self.lock:
            return {'id': self.id, 'status': self.status, 'progress': self.progress,
                    'phase': self.phase, 'output': self.output, 'error': self.error,
                    'logs': list(self.logs), 'source': self.parameters.source,
                    'format': self.parameters.format, 'started': self.started,
                    'model_kind': self.parameters.model_kind,
                    'operation': getattr(self.parameters, 'operation', 'convert'),
                    'outputs': list(self.outputs), 'result': self.result, 'tokenizer': self.tokenizer,
                    'indeterminate': (self.progress == 0 or self.parameters.model_kind == 'text_encoder' or
                                      getattr(self.parameters, 'operation', '') in {'components', 'analyze', 'download', 'tokenizer_repair'}) and self.status in {'queued', 'running', 'cancelling'},
                    'finished': self.finished}

    def emit(self, event):
        """Accept the existing pipeline's queue events without a second queue."""
        with self.lock:
            if event[0] == 'log':
                self.logs.append(str(event[1]))
                logging.info('[job %s] %s', self.id[:8], event[1])
            elif event[0] == 'progress_frac':
                self.progress = max(0.0, min(1.0, event[1]))
                self.phase = event[2]
            elif event[0] == 'progress':
                self.progress = event[1] / event[2] if event[2] else 0
                self.phase = f'Tensor {event[1]} of {event[2]}'

    def run(self):
        """Use existing atomic writers; cancellation remains cooperative."""
        params = self.parameters
        with self.lock:
            self.status = 'running'
        try:
            if self.cancel.is_set():
                raise ConversionCancelled('cancelled')
            operation = getattr(params, 'operation', 'convert')
            if operation not in {'analyze', 'components', 'download', 'civitai_download'}:
                # Folder selections may name a new ComfyUI output directory.
                Path(params.destination).parent.mkdir(parents=True, exist_ok=True)
            callbacks = {'on_log': lambda message: self.emit(('log', message)),
                         'cancel_event': self.cancel}
            if operation == 'civitai_download':
                key, _ = self.credentials.resolve()
                output = download_model(params.source, params.file_id, params.destination, key,
                    overwrite=params.overwrite,
                    on_progress=lambda fraction, phase: self.emit(('progress_frac', fraction, phase)),
                    **callbacks)
            elif operation == 'download':
                def transfer_phase(index, total, message):
                    # Counts describe shards, not bytes: never show a fake percentage.
                    with self.lock:
                        self.phase = f'{message} ({index + 1}/{total})'
                revision = params.revision if re.fullmatch(r'[0-9a-fA-F]{40}', params.revision) else inspect_repo(params.source, params.revision)['revision']
                output = download_repo_as_single_safetensors(params.source, params.destination,
                    subfolder=params.subfolder, revision=revision,
                    overwrite=params.overwrite, on_progress=transfer_phase, **callbacks)
            elif operation == 'tokenizer_repair':
                if check_tokenizer(params.source).get('repair_kind') == 'runtime':
                    output = repair_runtime_tokenizer(params.source, params.tokenizer, **callbacks)
                else:
                    output = repair_tokenizer(params.source, params.destination, params.tokenizer,
                                              **callbacks)
            elif operation == 'tokenizer_check':
                self.tokenizer = check_tokenizer(params.source)
                output = params.source
            elif operation == 'analyze':
                results = analyze_components(params.source, params.destination, cancel_event=self.cancel)
                with self.lock:
                    self.result = [asdict(item) | {'status': item.status} for item in results]
                output = ''
            elif operation == 'components':
                def analyzed(results):
                    with self.lock:
                        self.result = [asdict(item) | {'status': item.status} for item in results]
                def published(path):
                    # Keep completed component paths visible even after cancellation.
                    with self.lock:
                        self.outputs.append(path)
                written = extract_components(params.source, params.destination,
                    extract_vae='vae' in params.components,
                    extract_clip_l='clip_l' in params.components,
                    extract_clip_g='clip_g' in params.components,
                    overwrite=params.overwrite, on_output=published,
                    reuse_identical=params.reuse_identical, on_analysis=analyzed, **callbacks)
                if not written:
                    raise ValueError('No selected embedded SDXL components found')
                output = '\n'.join(item.path for item in written)
                actions = {item.name: 'Reused local reference' if item.reused else 'Exported' for item in written}
                with self.lock:
                    self.result = [item | {'action': actions.get(item['name'], 'Not found')} for item in self.result]
            elif operation in {'pad_tokens', 'restore_5d'}:
                callbacks['on_progress'] = lambda index, total, key: self.emit(('progress', index, total, key))
                if operation == 'pad_tokens':
                    fix_pad_tokens(params.source, params.destination, overwrite=params.overwrite, **callbacks)
                else:
                    fix_5d_tensors(params.source, params.destination, fix_path=params.sidecar or None,
                                   overwrite=params.overwrite, **callbacks)
                output = params.destination
            elif params.model_kind == 'text_encoder':
                output = convert_text_encoder_any(
                    params.source, params.base_repo_id, params.destination, params.format,
                    on_log=lambda message: self.emit(('log', message)),
                    cancel_event=self.cancel, overwrite=params.overwrite)
            elif params.container == 'gguf':
                # The shared pipeline only needs queue.put; no polling thread.
                output = _pipeline(params.source, params.destination, params.format,
                                   params.executable, params.threads, params.keep_intermediate,
                                   params.overwrite, self, self.cancel, gguf_backend=params.gguf_backend)
            else:
                output, _ = convert_to_safetensors(
                    params.source, params.destination, target_key=params.format,
                    overwrite=params.overwrite, precision_profile=params.precision_profile,
                    cancel_event=self.cancel, log_tensor_every=25,
                    on_log=lambda message: self.emit(('log', message)),
                    on_progress=lambda index, total, key: self.emit(('progress', index, total, key)))
            if (operation in {'download', 'civitai_download', 'tokenizer_repair'} or params.model_kind == 'text_encoder') and str(output).lower().endswith('.safetensors'):
                # A successful download need not be a self-contained native encoder.
                try:
                    self.tokenizer = check_tokenizer(output)
                except Exception:
                    self.tokenizer = {'status': 'not_checked', 'repairable': False,
                                      'message': 'Tokenizer inspection could not complete.'}
            with self.lock:
                # Publishing an output wins a late cancellation: report success
                # truthfully if the atomic writer already completed.
                self.output, self.status, self.progress = str(output), 'succeeded', 1.0
                self.phase = 'Analysis complete' if operation == 'analyze' else 'Job complete'
        except Exception as exc:
            with self.lock:
                cancelled = isinstance(exc, ConversionCancelled) or str(exc) == 'cancelled'
                self.status = 'cancelled' if cancelled else 'failed'
                self.error = '' if cancelled else (
                    str(exc) if operation == 'civitai_download' and isinstance(exc, CivitaiError) else
                    'Civitai download failed. Check access, connection and local storage; partial files are retained.'
                    if operation == 'civitai_download' else
                    download_error(exc) if operation == 'download' else str(exc))
                self.phase = 'Cancelled' if cancelled else 'Job failed'
        finally:
            gc.collect()
            with self.lock:
                self.finished = time.time()

    put = emit


class ToolRequest(BaseModel):
    """Local extraction/repair inputs; destination means models root for extraction."""

    model_config = ConfigDict(extra='forbid')
    operation: Literal['analyze', 'components', 'diffusion', 'pad_tokens', 'restore_5d', 'tokenizer_repair', 'tokenizer_check']
    source: str = Field(min_length=1, max_length=4096)
    destination: str = Field(default='', max_length=4096)
    sidecar: str = Field(default='', max_length=4096)
    tokenizer: str = Field(default='', max_length=4096)
    components: list[Literal['vae', 'clip_l', 'clip_g']] = Field(default_factory=lambda: ['clip_l', 'clip_g'], max_length=3)
    overwrite: bool = False
    reuse_identical: bool = True
    container: Literal['gguf', 'safetensors'] = 'safetensors'
    format: str = 'F16'
    model_kind: Literal['diffusion'] = 'diffusion'


class DownloadRequest(BaseModel):
    """Hub model repo and local output folder; no browser-supplied credentials."""

    model_config = ConfigDict(extra='forbid')
    source: str = Field(min_length=1, max_length=256)
    destination: str = Field(default='', max_length=4096)
    revision: str = Field(default='main', min_length=1, max_length=256)
    subfolder: str | None = Field(default=None, max_length=1024)
    overwrite: bool = False
    operation: Literal['download'] = 'download'
    model_kind: Literal['diffusion'] = 'diffusion'
    format: Literal['safetensors'] = 'safetensors'


class CivitaiKeyRequest(BaseModel):
    """Write-only credential input; kept separate from job parameters and history."""

    model_config = ConfigDict(extra='forbid')
    key: str = Field(default='', max_length=1024, repr=False)
    source: Literal['direct', 'environment', 'windows_vault'] = 'direct'
    persist: bool = False


class CivitaiDownloadRequest(BaseModel):
    """Version/file identity only; secrets are resolved by the worker, not job history."""

    model_config = ConfigDict(extra='forbid')
    source: str = Field(min_length=1, max_length=1024)
    file_id: int = Field(default=0, ge=0, le=999999999999)
    destination: str = Field(default='', max_length=4096)
    overwrite: bool = False
    operation: Literal['civitai_download'] = 'civitai_download'
    model_kind: Literal['diffusion'] = 'diffusion'
    format: Literal['safetensors', 'gguf'] = 'safetensors'


def download_error(exc: Exception) -> str:
    """Expose actionable download errors without HTTP headers, tokens or signed URLs."""
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    if status in {401, 403}:
        return 'Hugging Face access denied. Configure a server-side token and accept any model access conditions.'
    if status == 404:
        return 'Hugging Face repository, revision or file not found, or not accessible to your account.'
    if status == 429:
        return 'Hugging Face rate limit reached. Retry later.'
    if (isinstance(exc, ValueError) or type(exc) in {RuntimeError, OSError, FileExistsError, PermissionError}) and status is None:
        message = str(exc)
        token = _hub_token()
        return message.replace(token, '[redacted]') if token else message
    return 'Could not contact Hugging Face. Check the repository, access and connection, then retry.'


def create_app() -> FastAPI:
    """Create an isolated API with bounded job history and same-origin access."""
    token = secrets.token_urlsafe(32)
    civitai_credentials = CivitaiCredentials()
    jobs: dict[str, Job] = {}
    jobs_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        """Signal cooperative cancellation when the API shuts down."""
        yield
        with jobs_lock:
            for job in jobs.values():
                job.cancel.set()

    app = FastAPI(title='safetensors workbench', lifespan=lifespan)
    app.state.civitai_credentials = civitai_credentials
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', '[::1]'])

    def authorize(request: Request, x_workbench_token: str = Header(default='')):
        """Require a process-local token and reject foreign browser origins."""
        origin = request.headers.get('origin')
        # Vite development uses its own loopback origin; production is same origin.
        allowed = {str(request.base_url).rstrip('/'), 'http://127.0.0.1:5173', 'http://localhost:5173'}
        if origin and origin not in allowed:
            raise HTTPException(403, 'Untrusted origin')
        if not secrets.compare_digest(x_workbench_token, token):
            raise HTTPException(403, 'Missing or invalid workbench session')

    protected = [Depends(authorize)]

    @app.get('/api/civitai/credentials', dependencies=protected)
    def civitai_status(response: Response):
        """Expose presence/source only; credentials never enter config or job history."""
        response.headers['Cache-Control'] = 'no-store'
        return civitai_credentials.status()

    @app.post('/api/civitai/credentials', dependencies=protected)
    async def civitai_key(request: Request, response: Response):
        """Accept write-only keys without reflecting invalid secret input in errors."""
        response.headers['Cache-Control'] = 'no-store'
        try:
            # FastAPI's default validation errors echo input: parse secrets ourselves.
            params = CivitaiKeyRequest.model_validate(await request.json())
        except Exception:
            raise HTTPException(400, 'Invalid credential request.') from None
        try:
            return civitai_credentials.set(params.key, params.persist, params.source)
        except CredentialError as exc:
            raise HTTPException(400, str(exc)) from None
        except (ValueError, OSError):
            raise HTTPException(400, 'Could not update the Civitai key. Check the key and selected storage.') from None

    @app.get('/api/support', dependencies=protected)
    def support():
        """Expose shared project classifications and reasons, without new compatibility claims."""
        return build_workbench_support_tables()

    @app.get('/api/config')
    def config(response: Response):
        """Return process-local configuration without caching the session token."""
        response.headers['Cache-Control'] = 'no-store'
        return {'token': token, 'formats': {'gguf': ALL_QUANT_CHOICES, 'safetensors': SAFETENSORS_DTYPE_CHOICES},
                'text_encoder_formats': {
                    container: [(label, key) for label, key in TEXT_ENCODER_FORMAT_CHOICES
                                if (key in TEXT_ENCODER_SAFETENSORS_FORMATS) == (container == 'safetensors')]
                    for container in ('gguf', 'safetensors')},
                'executable': str(find_exe() or ''), 'home': str(Path.home()),
                'platform': os.name, 'history_persistent': False,
                'hf_authenticated': bool(_hub_token() or get_token())}

    @app.get('/api/files', dependencies=protected)
    def files(path: str = '', directories_only: bool = False):
        """Browse local paths without uploading large checkpoints."""
        folder = Path(path).expanduser() if path else Path.home()
        try:
            folder = folder.resolve(strict=True)
            if not folder.is_dir():
                raise HTTPException(400, 'Choose a directory')
            entries = []
            for child in folder.iterdir():
                try:
                    directory = child.is_dir()
                    if directory or (not directories_only and child.suffix.lower() in MODEL_SUFFIXES):
                        entries.append({'name': child.name, 'path': str(child), 'directory': directory,
                                        'size': 0 if directory else child.stat().st_size})
                except OSError:
                    continue
            entries.sort(key=lambda entry: (not entry['directory'], entry['name'].lower()))
            return {'path': str(folder), 'parent': str(folder.parent), 'entries': entries[:1000],
                    'truncated': len(entries) > 1000}
        except OSError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get('/api/locations', dependencies=protected)
    def locations():
        """Return current drives and common folders for both source/output dialogs."""
        return filesystem_locations()

    def resolve(params):
        """Resolve output naming and enforce format/source/overwrite guards."""
        source = Path(params.source.strip()).expanduser()
        if not source.is_file() or source.suffix.lower() not in MODEL_SUFFIXES - {'.gguf'}:
            raise HTTPException(400, 'Choose an existing safetensors or checkpoint source')
        params.source = str(source.resolve())
        if params.gguf_backend != 'native':
            if params.model_kind != 'diffusion' or params.container != 'gguf' or params.precision_profile != 'auto':
                raise HTTPException(400, 'Selected backend applies only to diffusion GGUF with the default precision profile')
            try:
                validate_gguf_backend(params.source, params.format, params.gguf_backend,
                                      executable=params.executable, threads=params.threads)
            except Exception as exc:
                raise HTTPException(400, str(exc)) from exc
        choices = TEXT_ENCODER_FORMAT_CHOICES if params.model_kind == 'text_encoder' else (
            ALL_QUANT_CHOICES if params.container == 'gguf' else SAFETENSORS_DTYPE_CHOICES)
        if params.model_kind == 'diffusion' and params.container == 'gguf':
            choices = [*choices, *KREA_CHOICES, *EXTENDED_CHOICES]
        if params.format not in {key for _, key in choices}:
            raise HTTPException(400, 'Unsupported quantization format')
        if params.model_kind == 'text_encoder':
            if (params.format in TEXT_ENCODER_SAFETENSORS_FORMATS) != (params.container == 'safetensors'):
                raise HTTPException(400, 'Text-encoder format does not match the output container')
            if params.precision_profile != 'auto' or params.executable or params.threads or params.keep_intermediate:
                raise HTTPException(400, 'Diffusion advanced settings do not apply to text encoders')
            from conversion_service import _resolve_dst_te
            params.destination = _resolve_dst_te(params.source, params.destination, params.format) or (
                str(_strip_model_suffix(params.source)) + f'-{filename_suffix_for(params.format)}.{params.container}')
        elif params.container == 'gguf':
            from conversion_service import _resolve_dst
            params.destination = _resolve_dst(params.source, params.destination, params.format) or (
                str(_strip_model_suffix(params.source)) + f'-{params.format}.gguf')
        else:
            params.destination = _resolve_dst_st(params.source, params.destination, params.format) or (
                str(_strip_model_suffix(params.source)) + f'-{filename_suffix_for(params.format)}.safetensors')
        try:
            validate_output(params.source, params.destination, params.overwrite)
        except (OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return params

    def text_encoder_details(params):
        """Inspect original prefixes and reject known ComfyUI-incompatible outputs offline."""
        detected = detect_text_encoder_family(load_state_dict(params.source, strip_prefixes=False))
        manual = _VENDORED_REPOS.get(params.base_repo_id.strip()) if params.container == 'gguf' else None
        if manual and detected and manual != detected:
            raise ValueError(f'Base model override ({manual}) does not match detected weights ({detected}).')
        family = manual or detected
        key = ('GGUF' if params.container == 'gguf' else
               _TEXT_ENCODER_SAFETENSORS_TARGET_KEY.get(params.format, params.format))
        support = text_encoder_support_level(family, key) if family else 'unknown'
        reason = text_encoder_support_reason(family, key) if family else None
        from original_text_gguf import ORIGINAL_FAMILIES, LOADER_NOTE as ORIGINAL_NOTE
        if params.container == 'gguf' and family in ORIGINAL_FAMILIES:
            support, reason = 'unknown', ORIGINAL_NOTE
            if params.format == 'Q8_CR_TEXT_ONLY':
                if family != 'qwen3-vl':
                    raise ValueError('Explicit text-only Q8_CR requires Qwen3-VL')
                reason = 'Krea Q8_CR text-only export: removes the vision tower; not a full VL encoder.'
        elif params.format == 'Q8_CR_TEXT_ONLY':
            raise ValueError('Explicit text-only Q8_CR requires Qwen3-VL')
        if support == SUPPORT_BAD:
            raise ValueError((reason or f'{family} is not supported in {params.format} by ComfyUI.') +
                             ' Choose F16 safetensors or a supported format.')
        if params.container == 'gguf' and not family and not params.base_repo_id.strip():
            raise ValueError('Unknown text-encoder family. Enter the original base model repo ID or use safetensors.')
        return detected or family or 'Unknown family', support, reason

    @app.post('/api/inspect', dependencies=protected)
    def inspect(params: ConversionRequest):
        """Detect architecture and calculate source-aware payload estimates."""
        params = resolve(params)
        try:
            if params.model_kind == 'text_encoder':
                family, support, reason = text_encoder_details(params)
                # llama.cpp has a different writer: do not apply diffusion GGUF estimates.
                target_key = _TEXT_ENCODER_SAFETENSORS_TARGET_KEY.get(params.format, params.format)
                breakdown = (safetensors_output_size_breakdown(
                    params.source, target_key, text_encoder_safetensors_arch(params.source, target_key),
                    strip_prefixes=False)
                    if params.container == 'safetensors' else None)
                return {'architecture': family, 'source_bytes': Path(params.source).stat().st_size,
                        'estimated_bytes': breakdown['total'] if breakdown else None,
                        'destination': params.destination, 'support': support, 'support_reason': reason,
                        'tokenizer': check_tokenizer(params.source)}
            arch = detect_arch(load_state_dict(params.source))
            if params.container == 'gguf':
                available = ([*KREA_CHOICES, *[(label, key) for label, key in EXTENDED_CHOICES if key not in {item[1] for item in KREA_CHOICES}]] if arch.arch == 'krea2' else
                             EXTENDED_CHOICES if arch.arch in EXTENDED_ARCHES else ALL_QUANT_CHOICES)
                # Molbal protection differs from our native planner. No borrowed estimate.
                size = None if arch.arch in EXTENDED_ARCHES or arch.arch in ('krea2', 'ernie_image') else estimate_output_size(params.source, params.format)
                breakdown = None
            else:
                breakdown = safetensors_output_size_breakdown(params.source, params.format, arch,
                                                             precision_profile=params.precision_profile)
                size = breakdown['total'] if breakdown else None
            result = {'architecture': arch.arch, 'source_bytes': Path(params.source).stat().st_size,
                      'estimated_bytes': size, 'breakdown': breakdown, 'destination': params.destination}
            if params.container == 'gguf':
                result['formats'] = available
                if arch.arch == 'ernie_image':
                    result.update(backend='original', support='unknown', support_reason='Requires Original Diffusion Model (S2GGUF); native ComfyUI architecture support and full weight RAM are required.')
                if arch.arch in EXTENDED_ARCHES:
                    result.update(backend='molbal', support='unknown', support_reason=EXTENDED_NOTE)
                if arch.arch == 'krea2':
                    result.update(backend='molbal', support='unknown', support_reason=LOADER_NOTE)
            return result
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post('/api/jobs', status_code=202, dependencies=protected)
    def start(params: ConversionRequest):
        """Start one conversion, rejecting concurrent jobs to bound memory."""
        params = resolve(params)
        if params.model_kind == 'text_encoder':
            try:
                text_encoder_details(params)
            except Exception as exc:
                # Invalid checkpoint headers must surface as input errors,
                # including format-specific exceptions from safetensors/torch.
                raise HTTPException(400, str(exc)) from exc
        if params.model_kind == 'diffusion' and params.container == 'gguf':
            try:
                arch = detect_arch(load_state_dict(params.source))
                if arch.arch in EXTENDED_ARCHES or (arch.arch == 'krea2' and params.format not in {key for _, key in KREA_CHOICES}):
                    validate_extended_request(params.source, params.format, arch.arch)
                    if params.executable or params.threads or params.keep_intermediate or params.precision_profile != 'auto':
                        raise ValueError('Extended models use their pinned CPU backend without diffusion overrides')
                elif arch.arch == 'krea2':
                    validate_krea_request(params.source, params.format)
                    if params.executable or params.threads or params.keep_intermediate or params.precision_profile != 'auto':
                        raise ValueError('Krea GGUF uses its pinned streaming backend; diffusion advanced settings do not apply.')
                elif params.format not in {key for _, key in ALL_QUANT_CHOICES}:
                    raise ValueError('This GGUF format is available only for Krea models.')
            except Exception as exc:
                raise HTTPException(400, str(exc)) from exc
        if params.model_kind == 'diffusion' and params.container == 'gguf' and params.format in LLAMA_QUANT_KEYS and params.gguf_backend == 'native' and arch.arch not in EXTENDED_ARCHES and arch.arch not in ('krea2', 'ernie_image'):
            executable = Path(params.executable) if params.executable else find_exe()
            if not executable or not Path(executable).is_file():
                raise HTTPException(400, 'This format requires llama-quantize. Set its path in Advanced.')
            params.executable = str(executable)
        return enqueue(params)

    def enqueue(params):
        """Share the single-worker limit across conversion, extraction and repair."""
        with jobs_lock:
            if any(job.snapshot()['status'] in {'queued', 'running', 'cancelling'} for job in jobs.values()):
                raise HTTPException(409, 'A job is already running. Wait or cancel it first.')
            # ponytail: one worker bounds model RAM; add scheduling only if needed.
            while len(jobs) >= 20:
                del jobs[next(iter(jobs))]
            job = Job(params, civitai_credentials)
            jobs[job.id] = job
            job.thread = threading.Thread(target=job.run, daemon=True)
            job.thread.start()
            return job.snapshot()

    def resolve_download(params):
        """Reject unsafe repo paths and resolve an optional local output directory."""
        try:
            params.source = params.source.strip()
            validate_repo_id(params.source)
            params.revision = params.revision.strip()
            if not params.revision:
                raise ValueError('Enter a revision or use main')
            if params.subfolder is not None:
                params.subfolder = params.subfolder.strip()
                _validate_relative_path(params.subfolder)
            if params.destination.strip():
                folder = Path(params.destination.strip()).expanduser()
                if folder.exists() and not folder.is_dir():
                    raise ValueError('Choose an output directory')
                params.destination = str(folder.resolve())
        except (OSError, ValueError) as exc:
            raise HTTPException(400, download_error(exc)) from exc
        return params

    @app.post('/api/hf/inspect', dependencies=protected)
    def inspect_hf(params: DownloadRequest):
        """List checkpoint folders and pin the revision without downloading tensors."""
        params = resolve_download(params)
        try:
            return inspect_repo(params.source, params.revision)
        except Exception as exc:
            raise HTTPException(400, download_error(exc)) from exc

    @app.post('/api/hf/download', status_code=202, dependencies=protected)
    def download_hf(params: DownloadRequest):
        """Run the existing streaming downloader under the shared job/cancel limit."""
        params = resolve_download(params)
        if not params.destination:
            raise HTTPException(400, 'Choose an output directory')
        return enqueue(params)

    @app.post('/api/civitai/inspect', dependencies=protected)
    def inspect_civitai(params: CivitaiDownloadRequest):
        """Resolve version/file choices without transferring model weights."""
        try:
            key, _ = civitai_credentials.resolve()
            return inspect_version(params.source, key)
        except CivitaiError as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception:
            raise HTTPException(400, 'Could not inspect Civitai. Check access and connection.') from None

    @app.post('/api/civitai/download', status_code=202, dependencies=protected)
    def download_civitai(params: CivitaiDownloadRequest):
        """Use the shared worker/cancel limit with canonical, credential-free identity."""
        try:
            version, linked_file = parse_source(params.source)
            if linked_file and params.file_id and linked_file != params.file_id:
                raise CivitaiError('Selected file does not match the download link.')
            params.source = str(version)
            params.file_id = params.file_id or linked_file or 0
            if not params.file_id:
                raise CivitaiError('Select a model file first.')
            if not params.destination.strip():
                raise CivitaiError('Choose an output directory.')
            folder = Path(params.destination.strip()).expanduser()
            if folder.exists() and not folder.is_dir():
                raise CivitaiError('Choose an output directory.')
            params.destination = str(folder.resolve())
            if not civitai_credentials.resolve()[0]:
                raise CivitaiError('Set a Civitai API key before downloading.')
        except CivitaiError as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception:
            raise HTTPException(400, 'Could not prepare Civitai download. Check credentials and output folder.') from None
        return enqueue(params)

    @app.post('/api/tools', status_code=202, dependencies=protected)
    def tools(params: ToolRequest):
        """Validate tool-specific paths and run existing backends in the shared worker."""
        source = Path(params.source.strip()).expanduser()
        repair = params.operation in {'pad_tokens', 'restore_5d'}
        if not source.is_file() or source.suffix.lower() != ('.gguf' if repair else '.safetensors'):
            raise HTTPException(400, 'Choose an existing GGUF' if repair else 'Choose an existing safetensors checkpoint')
        params.source = str(source.resolve())
        if params.operation == 'tokenizer_check':
            if params.destination.strip() or params.tokenizer or params.sidecar or params.overwrite:
                raise HTTPException(400, 'Tokenizer inspection is read-only; output and repair options must be empty')
            return enqueue(params)
        if params.operation == 'tokenizer_repair':
            try:
                tokenizer = Path(params.tokenizer.strip()).expanduser()
                runtime = check_tokenizer(source).get('repair_kind') == 'runtime'
                if runtime:
                    if not params.tokenizer.strip() or not tokenizer.is_dir() or params.destination.strip() or params.overwrite or params.sidecar:
                        raise ValueError('Runtime repair requires a healthy tokenizer directory; destination and overwrite must be empty/disabled')
                    params.tokenizer = str(tokenizer.resolve())
                    return enqueue(params)
                if not params.tokenizer.strip() or not tokenizer.is_file() or tokenizer.suffix.lower() not in {'.json', '.model'}:
                    raise ValueError('Choose the exact model repository tokenizer JSON or SentencePiece .model file')
                destination = source.with_name(source.stem + '-tokenizer-fixed.safetensors')
                if params.destination.strip():
                    destination = Path(params.destination.strip()).expanduser()
                if destination.suffix.lower() != '.safetensors' or params.overwrite:
                    raise ValueError('Tokenizer repair requires a new safetensors output; overwrite is disabled')
                validate_output(source, destination, False)
                params.tokenizer, params.destination = str(tokenizer.resolve()), str(destination.resolve())
                if params.sidecar:
                    raise ValueError('A sidecar only applies to 5D restoration')
            except (ValueError, OSError) as exc:
                raise HTTPException(400, str(exc)) from exc
            return enqueue(params)
        if params.tokenizer:
            raise HTTPException(400, 'Tokenizer input only applies to tokenizer repair')
        if params.sidecar and params.operation != 'restore_5d':
            raise HTTPException(400, 'A sidecar only applies to 5D restoration')
        try:
            if repair:
                destination = Path(params.destination.strip()).expanduser() if params.destination.strip() else source.with_name(source.stem + '-fixed.gguf')
                if destination.is_dir() or params.destination.endswith(('/', '\\')):
                    destination /= source.stem + '-fixed.gguf'
                if destination.suffix.lower() != '.gguf':
                    raise ValueError('Repair output must be a GGUF file')
                params.destination = str(destination.resolve())
                validate_output(source, destination, params.overwrite)
                if params.sidecar.strip():
                    sidecar = Path(params.sidecar.strip()).expanduser()
                    if not sidecar.is_file() or sidecar.suffix.lower() != '.safetensors':
                        raise ValueError('Choose an existing safetensors sidecar')
                    params.sidecar = str(sidecar.resolve())
                    validate_output(sidecar, destination, params.overwrite)
                else:
                    params.sidecar = ''
            else:
                root = Path(params.destination.strip()).expanduser() if params.destination.strip() else default_output_root(source)
                if root.exists() and not root.is_dir():
                    raise ValueError('Choose a models root directory')
                params.destination = str(root.resolve())
                if params.operation == 'components' and not params.components:
                    raise ValueError('Select at least one component')
                if params.operation == 'diffusion':
                    # Conversion already filters checkpoint keys to the diffusion model.
                    return start(ConversionRequest(source=params.source,
                        destination=str(root / 'diffusion_models') + os.sep,
                        container=params.container, format=params.format, overwrite=params.overwrite))
        except (OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

        return enqueue(params)

    @app.get('/api/jobs', dependencies=protected)
    def history():
        """Return recent jobs in newest-first order."""
        with jobs_lock:
            return [job.snapshot() for job in reversed(list(jobs.values()))]

    def get_job(job_id):
        """Look up a retained job or return HTTP 404."""
        with jobs_lock:
            if job_id not in jobs:
                raise HTTPException(404, 'Job not found')
            return jobs[job_id]

    @app.get('/api/jobs/{job_id}', dependencies=protected)
    def state(job_id: str):
        """Return an atomic worker snapshot."""
        return get_job(job_id).snapshot()

    @app.post('/api/jobs/{job_id}/cancel', dependencies=protected)
    def cancel(job_id: str):
        """Signal cooperative cancellation without deleting published outputs."""
        job = get_job(job_id)
        with job.lock:
            if job.status in {'queued', 'running', 'cancelling'}:
                job.cancel.set()
                job.status, job.phase = 'cancelling', 'Stopping safely…'
        return job.snapshot()

    @app.get('/')
    def index():
        """Serve the built workbench or explain the missing build."""
        if not (DIST / 'index.html').is_file():
            raise HTTPException(503, 'Build the frontend first: cd frontend && npm ci && npm run build')
        return FileResponse(DIST / 'index.html', headers={'Cache-Control': 'no-store'})

    if (DIST / 'assets').is_dir():
        app.mount('/assets', StaticFiles(directory=DIST / 'assets'), name='assets')
    return app


def open_browser_when_ready(url, timeout=60):
    """Open the launcher URL only after HTTP startup, never before server binding."""
    import urllib.error
    import urllib.request
    import webbrowser

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                ready = response.status == 200
        except (OSError, urllib.error.URLError):
            ready = False
        if ready:
            return webbrowser.open(url)
        time.sleep(0.2)
    return False


app = create_app()

if __name__ == '__main__':
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open-browser', action='store_true', help='Open the browser once HTTP startup completes')
    args = parser.parse_args()
    if args.open_browser:
        threading.Thread(target=open_browser_when_ready, args=(f'http://127.0.0.1:{args.port}/',), daemon=True).start()
    uvicorn.run(app, host='127.0.0.1', port=args.port)
