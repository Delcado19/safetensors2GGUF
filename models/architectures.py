"""Model architecture definitions and detection logic for safetensors-to-GGUF conversion."""

import copy
import torch
from tqdm import tqdm
from safetensors.torch import save_file
from conversion_io import atomic_output

QUANTIZATION_THRESHOLD = 1024
REARRANGE_THRESHOLD = 512
MAX_TENSOR_NAME_LENGTH = 127
MAX_TENSOR_DIMS = 4


def protected_key(model_arch, key):
    """Match legacy substrings and frozen anchored/glob protection rules consistently."""
    from fnmatch import fnmatchcase
    for pattern in (*getattr(model_arch, 'keys_hiprec', ()), *getattr(model_arch, 'keys_noquant', ())):
        if pattern.startswith('^'):
            if fnmatchcase(key, pattern[1:] + '*'):
                return True
        elif pattern in key:
            return True
    return False


class ModelTemplate:
    """Base class for all supported model architectures."""

    arch = "invalid"
    shape_fix = False
    keys_detect = []
    keys_banned = []
    keys_hiprec = []
    keys_ignore = []
    keys_unsqueeze = []  # 1D tensors that must be reshaped to [1, D] before writing
    # Tensors ComfyUI reads directly rather than through a quantization-aware
    # module, plus tensors whose raw shape model_detection reads before
    # dequantization. Keep them out of scaled/packed Safetensors formats in every
    # mode: FP8/INT8 scales would be ignored, while NVFP4 can also change shape.
    keys_shape_critical = []
    keys_no_nvfp4 = ()

    def handle_nd_tensor(self, key, data):
        """Handle tensors exceeding MAX_TENSOR_DIMS dimensions.

        Default implementation raises; subclasses that produce 5D tensors
        must override this to write a side-car fix file.
        """
        raise NotImplementedError(
            f"Tensor with unsupported dimensionality ({key} @ {data.shape}). "
            "Override handle_nd_tensor() for this architecture."
        )


class ModelFlux(ModelTemplate):
    arch = "flux"
    keys_detect = [
        ("transformer_blocks.0.attn.norm_added_k.weight",),
        ("double_blocks.0.img_attn.proj.weight",),
    ]
    keys_banned = ["transformer_blocks.0.attn.norm_added_k.weight"]
    # Matches tritant/ComfyUI_Kitchen_nvfp4_Converter's published Flux.1/Flux.2
    # blacklist verbatim (a community comfy_kitchen-based converter, shared
    # across their Flux.1-dev/Flux.1-Fill/Flux.2-dev/Flux.2-Klein-9b/Chroma
    # profiles) — embedders, guidance/vector/time conditioning, the AdaLN
    # modulation MLPs, and final_layer stay unquantized in *_MIXED modes.
    # docs/issues_analysis.md #15.
    keys_hiprec = [
        "txt_attn", "img_in", "txt_in", "time_in", "vector_in", "guidance_in",
        "final_layer", "class_embedding", "single_stream_modulation",
        "double_stream_modulation_img", "double_stream_modulation_txt",
    ]
    # ComfyUI's model_detection.py infers in_channels from img_in.weight.shape[1]
    # (already covered). Missing txt_in.weight/vector_in.in_layer.weight caused
    # a live crash 2026-08-13: plain NVFP4 halves txt_in.weight's on-disk last
    # dim (2 values/byte), model_detection.py reads that raw pre-dequant shape
    # to set context_in_dim (and re-sets hidden_size, redundant with img_in's),
    # so the Linear layer got built with half the correct input width --
    # RuntimeError: mat1 and mat2 shapes cannot be multiplied (1024x12288 and
    # 6144x4096) inside comfy_kitchen's NVFP4 dequantize-fallback path at
    # txt_in's forward() call. vector_in.in_layer.weight feeds vec_in_dim the
    # same way (model_detection.py line ~280) -- not yet crash-confirmed, but
    # the identical raw-shape-read pattern, added preemptively rather than
    # waiting for a second live crash. Both were already in keys_hiprec (so
    # *_MIXED was never affected), just missing from this list, which is the
    # one that also matters for plain (non-mixed) NVFP4/NVFP4_MIXED shape
    # safety -- see quantize_tensor_st()'s NVFP4/INT8 branches in
    # safetensors_quant.py, which check keys_shape_critical unconditionally.
    keys_shape_critical = ["img_in.weight", "txt_in.weight", "vector_in.in_layer.weight"]


class ModelSD3(ModelTemplate):
    arch = "sd3"
    keys_detect = [
        ("transformer_blocks.0.attn.add_q_proj.weight",),
        ("joint_blocks.0.x_block.attn.qkv.weight",),
    ]
    keys_banned = ["transformer_blocks.0.attn.add_q_proj.weight"]
    # ComfyUI's model_detection.py infers context_embedder_config from
    # context_embedder.weight.shape[1], and adm_in_channels from
    # y_embedder.mlp.0.weight.shape[1] -- same pattern as ModelFlux's
    # txt_in.weight/vector_in.in_layer.weight (see that class's comment).
    # NVFP4 halves the on-disk last dim; without this entry, ComfyUI infers
    # a corrupted adm_in_channels and crashes with a mat1/mat2 shape
    # mismatch in y_embedder.mlp on load (confirmed against a live ComfyUI
    # SD3-medium NVFP4 render).
    keys_shape_critical = ["context_embedder.weight", "y_embedder.mlp.0.weight"]


class ModelAura(ModelTemplate):
    arch = "aura"
    keys_detect = [
        ("double_layers.3.modX.1.weight",),
        ("joint_transformer_blocks.3.ff_context.out_projection.weight",),
    ]
    keys_banned = ["joint_transformer_blocks.3.ff_context.out_projection.weight"]
    # Same class of tensor Flux/Lumina2 already protect (see those classes'
    # comments): the AdaLN modulation Linears (modC/modX/modCX/modF -- produce
    # the per-block scale/shift/gate that's applied to the *entire* residual
    # stream, so quantization error there doesn't stay local like it does in
    # an attention/FFN weight) plus the input/time embedders and final output
    # projection. Found 2026-08-18 auditing aura_flow_0.3 render tests: NVFP4
    # and NVFP4_MIXED both showed a reproducible composition/lighting shift
    # vs. the F16 baseline even though NVFP4_MIXED should have been immune --
    # the only way *_MIXED still drifts is if the drifting tensors were never
    # in keys_hiprec to begin with (this class previously had none at all).
    keys_hiprec = [
        "modC", "modX", "modCX", "modF",
        "final_linear", "init_x_linear", "t_embedder", "cond_seq_linear",
    ]
    # ComfyUI's model_detection.py infers cond_seq_dim from cond_seq_linear.weight.shape[1]
    keys_shape_critical = ["cond_seq_linear.weight"]


class ModelHiDream(ModelTemplate):
    arch = "hidream"
    keys_detect = [
        (
            "caption_projection.0.linear.weight",
            "double_stream_blocks.0.block.ff_i.shared_experts.w3.weight",
        )
    ]
    keys_hiprec = [".ff_i.gate.weight", "img_emb.emb_pos"]
    # keys_shape_critical here is NOT about shape-based hyperparameter
    # inference (unet_config is all hardcoded constants, confirmed against
    # ComfyUI's model_detection.py) -- it's about tensors ComfyUI's HiDream
    # module loads via a raw state_dict assign that never goes through
    # MixedPrecisionOps' quantized-loading path (same class of bug as the
    # FP8 branch's CLIPTextModel_ position_embedding example in
    # safetensors_quant.py). Confirmed via live ComfyUI render for
    # ff_i.gate.weight (the MoE router, shape [4, 2560]): plain NVFP4
    # crashed on load ("size mismatch ... [4, 1280] ... [4, 2560]", NVFP4
    # halves the last dim) and plain INT8 produced severely corrupted
    # output (2026-08-17) -- both fixed by forcing this tensor to stay F16
    # in every quantization branch, same mechanism keys_shape_critical
    # already provides. img_emb.emb_pos added proactively on the same
    # reasoning (a raw nn.Parameter read, not present in the i1-dev
    # checkpoint tested here, so unconfirmed but same risk class).
    keys_shape_critical = [".ff_i.gate.weight", "img_emb.emb_pos"]


class CosmosPredict2(ModelTemplate):
    arch = "cosmos"
    keys_detect = [
        (
            "blocks.0.mlp.layer1.weight",
            "blocks.0.adaln_modulation_cross_attn.1.weight",
        )
    ]
    # pos_embedder was already protected; llm_adapter/final_layer/proj_out/
    # x_embedder/t_embedder/context_embedder match tritant/
    # ComfyUI_Kitchen_nvfp4_Converter's published "Anima" blacklist (Anima is
    # a cosmos_predict2-family checkpoint, same tensor naming convention —
    # also confirmed by Comfy-Org/comfy-quants' anima.md, which keeps the
    # entire first transformer block plus embedders/final_layer/llm_adapter
    # unquantized). docs/issues_analysis.md #15.
    keys_hiprec = [
        "pos_embedder", "llm_adapter", "final_layer", "proj_out",
        "x_embedder", "t_embedder", "context_embedder",
    ]
    keys_ignore = ["_extra_state", "accum_"]
    # ComfyUI's model_detection.py infers in_channels/model_channels from
    # x_embedder.proj.1.weight.shape[1]/.shape[0] (a genuine nn.Linear inside the
    # PatchEmbed Sequential, index 1 after the Rearrange at index 0). Optional
    # extra_pos_embedder.pos_emb_{h,w,t} are direct Parameters too, so no scaled
    # Safetensors loader can restore them.
    keys_shape_critical = ["x_embedder.proj.1.weight", "extra_pos_embedder.pos_emb_"]
    # ComfyUI's Anima embedding loads FP8/INT8, but cannot unpack NVFP4.
    keys_no_nvfp4 = ("llm_adapter.embed.weight",)


class ModelQwenImage(ModelTemplate):
    """Qwen-Image and Qwen-Image-Edit DiT (incl. 2509 multi-image edit variant).

    Shares tensor names with Flux/SD3 (e.g. transformer_blocks.0.attn.norm_added_k.weight,
    transformer_blocks.0.attn.add_q_proj.weight). Must be probed before ModelFlux/ModelSD3
    in arch_list, otherwise the banned-key heuristic there misclassifies Qwen-Image as
    a reference-format Flux/SD3 and aborts conversion.

    keys_detect mirrors upstream ComfyUI-GGUF tools/convert.py ModelQwenImage so that
    abliterated 2509 single-file checkpoints (e.g. jiangchengchengNLP/Qwen-Edit-2509-abliterated)
    convert cleanly without producing the false-positive "reference format" assertion.
    """

    arch = "qwen_image"
    keys_detect = [
        (
            "time_text_embed.timestep_embedder.linear_2.weight",
            "transformer_blocks.0.attn.norm_added_q.weight",
            "transformer_blocks.0.img_mlp.net.0.proj.weight",
        )
    ]
    # Union of tritant/ComfyUI_Kitchen_nvfp4_Converter's published Qwen-Image-
    # Edit-2511 and Qwen-Image-2512 blacklists — embedders, time-text
    # conditioning, the output norm/projection and the image AdaLN modulation
    # stay unquantized in *_MIXED modes. docs/issues_analysis.md #15.
    keys_hiprec = ["img_in", "txt_in", "time_text_embed", "norm_out", "proj_out", "img_mod.1"]
    # ComfyUI's model_detection.py infers in_channels from img_in.weight.shape[1]
    # (a Linear layer, same convention as Flux's img_in.weight)
    keys_shape_critical = ["img_in.weight"]


class ModelHyVid(ModelTemplate):
    arch = "hyvid"
    keys_detect = [
        (
            "double_blocks.0.img_attn_proj.weight",
            "txt_in.individual_token_refiner.blocks.1.self_attn_qkv.weight",
        )
    ]
    # ComfyUI's model_detection.py infers context_in_dim from
    # txt_in.input_embedder.weight.shape[1] (a genuine nn.Linear); img_in.proj.weight
    # is a Conv and safe — only shape[-1] (kernel width, never a multiple of 16) is
    # touched by our NVFP4 packing, and shape[1]/shape[2:] (in_channels/patch_size)
    # read by ComfyUI there are untouched.
    keys_shape_critical = ["txt_in.input_embedder.weight"]

    def handle_nd_tensor(self, key, data):
        """Write 5D tensor to a side-car safetensors file for later re-insertion.

        Accumulates only this instance's tensors (Issue #291: multiple 5D
        tensors). Never reads an earlier checkpoint's side-car. convert_file
        sets a unique fix_path and defers publication until the main output is
        ready; direct callers retain the legacy name and immediate export.
        """
        path = getattr(self, "fix_path", f"./fix_5d_tensors_{self.arch}.safetensors")
        if not hasattr(self, "_nd_tensors"):
            self._nd_tensors = {}
        self._nd_tensors[key] = torch.from_numpy(data).clone()
        if not getattr(self, "_defer_nd_write", False):
            with atomic_output(path, overwrite=True) as temporary:
                save_file(self._nd_tensors, temporary)
        tqdm.write(f"5D tensor prepared for side-car export: {key} {data.shape}")


class ModelWan(ModelHyVid):
    arch = "wan"
    keys_detect = [
        (
            "blocks.0.self_attn.norm_q.weight",
            "text_embedding.2.weight",
            "head.modulation",
        )
    ]
    # nn.Parameter — cannot load from BF16 source. text_embedding/time_embedding/
    # time_projection/head match tritant/ComfyUI_Kitchen_nvfp4_Converter's
    # published Wan2.2 blacklist. docs/issues_analysis.md #15.
    keys_hiprec = [".modulation", "text_embedding", "time_embedding", "time_projection", "head"]
    # ComfyUI's model_detection.py infers dim from head.modulation.shape[-1] — a 3D
    # nn.Parameter (1, 2, dim), NOT 1D, so the unconditional 1D-skip doesn't cover it.
    keys_shape_critical = ["head.modulation"]


class ModelLTXV(ModelTemplate):
    arch = "ltxv"
    keys_detect = [
        (
            "adaln_single.emb.timestep_embedder.linear_2.weight",
            "transformer_blocks.27.scale_shift_table",
            "caption_projection.linear_2.weight",
        )
    ]
    # nn.Parameter — cannot load from BF16 base quant
    keys_hiprec = ["scale_shift_table"]
    # ComfyUI's model_detection.py infers cross_attention_dim from
    # transformer_blocks.0.attn2.to_k.weight.shape[1]
    keys_shape_critical = ["transformer_blocks.0.attn2.to_k.weight"]


class ModelSDXL(ModelTemplate):
    arch = "sdxl"
    shape_fix = True
    keys_detect = [
        ("down_blocks.0.downsamplers.0.conv.weight", "add_embedding.linear_1.weight"),
        (
            "input_blocks.3.0.op.weight",
            "input_blocks.6.0.op.weight",
            "output_blocks.2.2.conv.weight",
            "output_blocks.5.2.conv.weight",
        ),
        ("label_emb.0.0.weight",),
    ]
    # Audited 2026-08-13 (docs/issues_analysis.md #9): ComfyUI's
    # model_detection.py infers context_dim from the first
    # "input_blocks.N.1.transformer_blocks.0.attn2.to_k.weight".shape[1] it
    # finds while scanning block indices dynamically (calculate_transformer_
    # depth() in a live ComfyUI-Easy-Install checkout, comfy_kitchen 0.2.30) --
    # unlike the DiT architectures above there's no single fixed key, but every
    # attn2.to_k.weight tensor in a stock SDXL UNet shares the same context_dim
    # (confirmed against a real checkpoint: input_blocks.4/5/7 all read
    # shape [*, 2048]), so protecting the substring covers whichever block the
    # scan actually reads without needing to pin the exact index.
    #
    # 2026-08-14: audit had missed "label_emb.0.0.weight" -- model_detection.py
    # reads its raw .shape[1] to infer adm_in_channels (2816 for stock SDXL).
    # NVFP4 halved that last dim on disk (2816 -> 1408), which doesn't match
    # any supported_models entry, so model_config_from_unet_config() returned
    # None and ComfyUI crashed on "'NoneType' object has no attribute
    # 'quant_config'" (comfy/model_detection.py:1273) trying to load a real
    # NVFP4/NVFP4_MIXED SDXL diffusion model in ComfyUI. Same failure mode as
    # the flux txt_in.weight/vector_in.in_layer.weight bug above -- a
    # shape-critical key that keys_detect already needs (line 252) but the
    # protection list didn't cover.
    keys_shape_critical = ["attn2.to_k.weight", "label_emb.0.0.weight"]


class ModelSD1(ModelTemplate):
    arch = "sd1"
    shape_fix = True
    keys_detect = [
        ("down_blocks.0.downsamplers.0.conv.weight",),
        (
            "input_blocks.3.0.op.weight",
            "input_blocks.6.0.op.weight",
            "input_blocks.9.0.op.weight",
            "output_blocks.2.1.conv.weight",
            "output_blocks.5.2.conv.weight",
            "output_blocks.8.2.conv.weight",
        ),
    ]
    # Audited 2026-08-13 -- see ModelSDXL comment above; same dynamic
    # attn2.to_k.weight scan applies (docs/issues_analysis.md #9).
    keys_shape_critical = ["attn2.to_k.weight"]


class ModelLumina2(ModelTemplate):
    arch = "lumina2"
    keys_detect = [
        ("cap_embedder.1.weight", "context_refiner.0.attention.qkv.weight")
    ]
    # nn.Parameter pads — BF16 causes size-doubling on load (Issue #419).
    # The rest of this list matches tritant/ComfyUI_Kitchen_nvfp4_Converter's
    # published "Z-Image-Base" per-architecture blacklist verbatim (a
    # community tool built directly on comfy_kitchen for this exact model),
    # cross-checked against real tensor names in a live checkpoint: attention
    # (all sublayers, not just qkv/out — also q_norm/k_norm etc.),
    # adaLN_modulation (the per-block scale/shift MLPs — confirmed by this
    # project's own per-tensor error audit as among the highest-error layers),
    # final_layer, and — the gap that was still open after #15's attention+
    # modulation fix stopped short of matching this list — the embedder/
    # refiner submodules that build the initial noise/caption representation
    # before the main transformer blocks even run: cap_embedder, x_embedder,
    # t_embedder, noise_refiner, context_refiner. "norm" isn't listed
    # separately here since norm weights are 1D and already covered
    # unconditionally by is_hiprec_st's n_dims==1 rule above.
    # docs/issues_analysis.md #15.
    keys_hiprec = [
        "x_pad_token", "cap_pad_token",
        "attention", "adaLN_modulation", "final_layer",
        "cap_embedder", "x_embedder", "t_embedder",
        "noise_refiner", "context_refiner",
    ]
    # ComfyUI NextDiT expects shape [1, D]; older checkpoints store them as [D]
    keys_unsqueeze = ["x_pad_token", "cap_pad_token"]
    # ComfyUI's model_detection.py infers cap_feat_dim from cap_embedder.1.weight.shape[1].
    # x_pad_token/cap_pad_token are also here (not just keys_hiprec): keys_hiprec only
    # protects tensors in *_MIXED mode, but NextDiT's __init__ hardcodes these
    # nn.Parameters to a fixed [1, dim] shape from the detected architecture — NVFP4
    # halving their last dim (2 values/byte) makes load_state_dict's strict shape check
    # fail outright even in non-mixed NVFP4 mode (confirmed: RuntimeError size mismatch
    # [1, 1920] vs [1, 3840], see docs/issues_analysis.md #14).
    keys_shape_critical = ["cap_embedder.1.weight", "x_pad_token", "cap_pad_token"]


class ModelErnieImage(ModelTemplate):
    arch = "ernie_image"
    keys_detect = [
        (
            "adaLN_modulation.1.weight",
            "layers.0.mlp.linear_fc2.weight",
            "x_embedder.proj.weight",
        )
    ]
    keys_hiprec = [
        "x_embedder",
        "text_proj",
        "time_embedding",
        "adaLN_modulation",
        "final_norm",
        "final_linear",
        "self_attention.norm",
    ]
    # ERNIE-Image's observed tensor list has no learned positional/register/class
    # embedding; RoPE is computed at runtime, so there is no raw-shape tensor to pin.
    keys_shape_critical = []


class ModelFlux3(ModelTemplate):
    """FLUX.3 Klein detection and precision guards from the pinned Molbal adapter."""

    arch = 'flux3'
    keys_detect = [('content_mode_blocks.image.0.attn_out.weight',
                    'content_mode_blocks.image_cond.0.attn_out.weight',
                    'single_stream_modulations.txt.lin.weight')]
    # The final latent projection is sensitive to patch-grid errors; input K=128 cannot use K256.
    keys_hiprec = ['^final_layer.image.linear.']
    keys_noquant = ['^emb_in.']
    keys_shape_critical = ['emb_in.']


class ModelKrea2(ModelTemplate):
    arch = "krea2"
    keys_detect = [
        ("first.weight", "blocks.0.attn.wq.weight", "txtfusion.projector.weight"),
    ]
    keys_hiprec = [
        "first.",
        "last.",
        "tmlp.",
        "tproj.",
        "txtmlp.",
        "txtfusion.",
        ".mod.lin",
        ".qknorm.",
    ]
    keys_shape_critical = [
        "first.weight",
        "txtfusion.projector.weight",
        # SimpleModulation.lin is read as a raw Parameter; ComfyUI casts it
        # directly and never consumes FP8/INT8/NVFP4 scale metadata.
        "last.modulation.lin",
    ]


# Additional model declarations from the preserved Apache-2.0 Molbal b77b9d8 snapshot.
class ModelLTXVUpsampler(ModelTemplate):
    arch = 'ltxv_upscaler'
    preserve_nd_shapes = True
    keys_detect = [('initial_conv.weight', 'post_upsample_res_blocks.0.conv2.bias', 'upsampler.0.weight', 'final_conv.weight')]
    keys_noquant = ['^']

class ModelIdeogram(ModelTemplate):
    arch = 'ideogram'
    keys_detect = [('t_embedding.mlp_in.weight', 'layers.0.attention.qkv.weight', 'final_layer.linear.weight')]

class ModelMinimaxH3(ModelTemplate):
    arch = 'minimax_h3'
    keys_detect = [('video_patch_proj.weight', 'audio_patch_proj.weight', 'blocks.0.attn.qkv_proj.weight', 'final_layer.video_out.weight')]
    keys_hiprec = ['adaln_t_table', '^video_patch_proj.', '^audio_patch_proj.', '^final_layer.', 'adaln_proj', 'modulation', '^blocks.*.attn.qkv_proj.', '^blocks.*.attn.out_proj.', '^blocks.*.mlp.fc2.']
    keys_noquant = ['^condition_proj.', '^token_refiner.', 'norm']

class ModelMinimaxH3VAE(ModelTemplate):
    arch = 'minimax_h3_vae'
    preserve_nd_shapes = True
    keys_detect = [('decoder.transformer_blocks.0.scale1', 'decoder.x_embedder.weight', 'encoder.down.5.block.0.conv1.weight')]

class ModelMiniMaxMusic3DiT(ModelTemplate):
    arch = 'minimax_music3'
    keys_detect = [('cond_layer_logits', 'latent_conditioners.0.weight', 'diffusion_transformer.transformer.layers.0.self_attn.to_qkv.weight', 'diffusion_transformer.transformer.project_in.weight')]
    keys_hiprec = ['cond_layer_', 'latent_conditioners.', 'preprocess_conv.', 'postprocess_conv.', 'timestep_features', 'rotary_pos_emb']

class ModelMiniMaxMusic3TextEncoder(ModelTemplate):
    arch = 'minimax_music3'
    keys_detect = [('model.embed_tokens_prefill.weight', 'model.embed_tokens_audio.weight', 'model.lm_head_pruned.weight', 'model.audio_decoder.audio_heads.0.weight', 'model.layers.0.self_attn.qkv_proj.weight')]
    keys_noquant = ['embed_tokens_prefill', 'embed_tokens_audio', 'audio_extra_embedding', 'audio_decoder.pos_embedding']

class ModelQwenImage21(ModelTemplate):
    arch = 'qwen_image21'
    keys_detect = [('txt_in.text_norm.weight', 'modulation.1.weight', 'transformer_blocks.0.attn.norm_q.weight', 'img_in.weight', 'proj_out.weight')]
    keys_noquant = ['^txt_in.', '^modulation.', '^time_text_embed.', '^norm_out.', '^img_in.', '^proj_out.', '.attn.norm_q.', '.attn.norm_k.']
    # ComfyUI infers the latent input width before unpacking NVFP4 weights.
    keys_no_nvfp4 = ('img_in.weight',)
    keys_q8_cr = ['transformer_blocks.*.attn.to_q.*', 'transformer_blocks.*.attn.to_k.*', 'transformer_blocks.*.attn.to_v.*', 'transformer_blocks.*.attn.to_out.*']


arch_list = [
    ModelFlux3,
    ModelLTXVUpsampler, ModelIdeogram, ModelMinimaxH3, ModelMinimaxH3VAE,
    ModelMiniMaxMusic3DiT, ModelQwenImage21,
    # ModelQwenImage must precede ModelFlux/ModelSD3 — Qwen-Image shares
    # transformer_blocks.0.attn.norm_added_k.weight and add_q_proj.weight
    # with those architectures, which would otherwise trigger their
    # reference-format keys_banned guard and abort conversion.
    ModelQwenImage,
    ModelFlux,
    ModelSD3,
    ModelAura,
    ModelHiDream,
    CosmosPredict2,
    ModelLTXV,
    ModelHyVid,
    ModelWan,
    ModelSDXL,
    ModelSD1,
    ModelLumina2,
    ModelErnieImage,
    ModelKrea2,
]


def is_model_arch(model, state_dict):
    """Return True if state_dict matches the given architecture class.

    Raises AssertionError if the model is detected but in a banned format
    (e.g. reference format instead of diffusers format).
    """
    matched = False
    invalid = False
    for match_list in model.keys_detect:
        if all(key in state_dict for key in match_list):
            matched = True
            invalid = any(key in state_dict for key in model.keys_banned)
            break
    assert not invalid, (
        "Model architecture not allowed for conversion. "
        "Use diffusers format, not reference format."
    )
    return matched


def detect_arch(state_dict):
    """Detect and return the matching architecture instance for state_dict.

    Raises AssertionError if no supported architecture is found.
    """
    for arch in arch_list:
        if is_model_arch(arch, state_dict):
            return arch()
    raise AssertionError(
        f"Unknown model architecture. Checked: {[a.arch for a in arch_list]}. "
        "If this is a standalone text encoder (not a diffusion checkpoint), "
        "use the 'Convert Text Encoder' tab instead -- this list only covers "
        "diffusion-model UNet/DiT architectures."
    )


def select_precision_profile(state_dict, model_arch, profile="auto"):
    """Return an independent safetensors policy; ambiguous variants stay conservative.

    Qwen Edit 2511 has an explicit checkpoint marker. Z-Image Base and Turbo
    share tensor signatures, so Turbo requires an explicit caller selection.
    GGUF architecture detection and existing class-level policies stay intact.
    """
    selected = copy.copy(model_arch)
    is_qwen_2511 = model_arch.arch == "qwen_image" and "__index_timestep_zero__" in state_dict
    if profile == "auto":
        profile = "qwen_edit_2511" if is_qwen_2511 else "conservative"
    if profile == "qwen_edit_2511":
        if not is_qwen_2511:
            raise ValueError("Qwen Edit 2511 profile requires its checkpoint variant marker")
        # Official Comfy Quants 2511 recipe protects image modulation in block
        # zero, rather than every block (the broader scope belongs to 2512).
        selected.keys_hiprec = [x for x in model_arch.keys_hiprec if x != "img_mod.1"] + ["transformer_blocks.0.img_mod.1"]
    elif profile == "z_image_turbo":
        if model_arch.arch != "lumina2":
            raise ValueError("Z-Image Turbo profile requires a Lumina2/Z-Image checkpoint")
        selected.keys_hiprec = [x for x in model_arch.keys_hiprec if x not in ("attention", "adaLN_modulation")]
    elif profile != "conservative":
        raise ValueError(f"Unknown precision profile: {profile}")
    selected.precision_profile = profile
    return selected
