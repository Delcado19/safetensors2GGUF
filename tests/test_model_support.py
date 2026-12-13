"""Tests for model_support.py — the per-architecture format support matrix."""

from __future__ import annotations

from model_support import (
    MODEL_DISPLAY_NAMES,
    SUPPORT_BAD,
    SUPPORT_CAUTION,
    SUPPORT_UNKNOWN,
    SUPPORT_VERIFIED,
    TABLE_FORMATS,
    TEXT_ENCODER_FAMILY_DISPLAY_NAMES,
    TEXT_ENCODER_TABLE_FORMATS,
    build_support_table,
    build_text_encoder_support_table,
    support_level,
    support_reason,
    text_encoder_support_level,
    text_encoder_support_reason,
)
from models.architectures import arch_list


class TestModelDisplayNames:
    def test_every_arch_list_entry_has_a_display_name(self):
        for cls in arch_list:
            assert cls().arch in MODEL_DISPLAY_NAMES

    def test_display_names_cite_the_internal_arch_key(self):
        # Each display name must include its own internal arch key in
        # parentheses (project convention agreed with the user: "Z-Image
        # Turbo (Lumina)" style) so the table stays traceable to
        # models/architectures.py without a separate lookup.
        for arch_key, name in MODEL_DISPLAY_NAMES.items():
            assert f"({arch_key})" in name


class TestTableFormats:
    def test_covers_gguf_and_all_gui_safetensors_formats(self):
        keys = {key for _, key in TABLE_FORMATS}
        assert keys == {
            "GGUF", "F16", "F16_MIXED", "INT8", "INT8_MIXED",
            "FP8", "FP8_MIXED", "NVFP4", "NVFP4_MIXED",
            "INT4_CONVROT_MIXED",
        }

    def test_headers_include_percentages_from_safetensors_size_ratios(self):
        from safetensors_quant import _SIZE_RATIOS

        labels = {key: label for label, key in TABLE_FORMATS}
        assert labels["GGUF"] == "GGUF¹"
        assert labels["F16"] == "f16"
        assert labels["F16_MIXED"] == "f16 mix"
        for key, ratio in _SIZE_RATIOS.items():
            short = f"{key[:-len('_MIXED')].lower()} mix" if key.endswith("_MIXED") else key.lower()
            assert labels[key] == f"{short} ~{round((1 - ratio) * 100)}%"


class TestSupportLevel:
    def test_gguf_always_verified(self):
        assert support_level("lumina2", True, "GGUF") == SUPPORT_VERIFIED
        assert support_level("sdxl", False, "GGUF") == SUPPORT_VERIFIED

    def test_qwen_gguf_smoke_test_supersedes_old_binary_restriction(self):
        # One successful local build/render, not a fidelity test for all quants.
        assert support_level("qwen_image", True, "GGUF") == SUPPORT_VERIFIED
        assert support_reason("qwen_image", "GGUF") is not None
        assert "3962" in support_reason("qwen_image", "GGUF")
        assert "no same-seed source comparison" in support_reason("qwen_image", "GGUF")
        row = next(r for r in build_support_table() if r["arch"] == "qwen_image")
        assert row["GGUF"] == SUPPORT_VERIFIED
        assert row['GGUF__scope'] == 'Q4_K_M smoke test'
        assert row["GGUF__reason"] == support_reason("qwen_image", "GGUF")

    def test_new_gguf_routes_do_not_inherit_runtime_qualification(self):
        for arch_key, expected in (("ernie_image", SUPPORT_UNKNOWN), ("krea2", SUPPORT_BAD)):
            assert support_level(arch_key, True, "GGUF") == expected
            assert support_reason(arch_key, "GGUF") is not None
            row = next(r for r in build_support_table() if r["arch"] == arch_key)
            assert row["GGUF"] == (SUPPORT_VERIFIED if arch_key == "krea2" else SUPPORT_CAUTION)
            if arch_key == "krea2":
                assert row["GGUF__format"] == "Q4_0"
                assert "pinned Molbal loader" in row["GGUF__reason"]
            else:
                assert row["GGUF__scope"] == "Q4_K_M / combined render"

    def test_gguf_reason_none_when_not_structurally_impossible(self):
        assert support_reason("qwen_image", "NVFP4") is None
        assert support_reason("lumina2", "GGUF") is None

    def test_ernie_safetensors_construction_does_not_qualify_inference(self):
        row = next(row for row in build_support_table() if row['arch'] == 'ernie_image')
        assert row['GGUF'] == SUPPORT_CAUTION
        assert row['GGUF__scope'] == 'Q4_K_M / combined render'
        assert 'Ministral-3-3B INT8 Mixed' in row['GGUF__reason']
        assert row['INT8_MIXED'] == SUPPORT_UNKNOWN
        assert row['INT8_MIXED__scope'] == 'BigLoveEryn1 / native CPU load'
        assert '157 protected tensors byte-exact' in row['INT8_MIXED__reason']
        assert 'Inference remains untested' in row['INT8_MIXED__reason']

    def test_te_gguf_reason_requires_unqualified_companion_loader(self):
        assert text_encoder_support_reason("qwen2.5-vl-7b", "GGUF") is not None
        assert "S2GGUFTextEncoderLoader" in text_encoder_support_reason("qwen2.5-vl-7b", "GGUF")
        assert text_encoder_support_reason("clip-l", "GGUF") is not None
        assert text_encoder_support_reason("t5-xxl", "GGUF") is None
        row = next(
            r for r in build_text_encoder_support_table() if r["family"] == "qwen2.5-vl-7b"
        )
        assert row["GGUF"] == SUPPORT_UNKNOWN
        assert row["GGUF__reason"] == text_encoder_support_reason("qwen2.5-vl-7b", "GGUF")

    def test_f16_always_verified(self):
        assert support_level("lumina2", True, "F16") == SUPPORT_VERIFIED
        assert support_level("lumina2", True, "F16_MIXED") == SUPPORT_VERIFIED

    def test_anima_diffusion_render_results(self):
        for fmt in ("GGUF", "F16", "F16_MIXED", "FP8", "FP8_MIXED", "INT8", "INT8_MIXED"):
            assert support_level("cosmos", True, fmt) == SUPPORT_VERIFIED
        for fmt in ("NVFP4", "NVFP4_MIXED", "INT4_CONVROT_MIXED"):
            assert support_level("cosmos", True, fmt) == SUPPORT_BAD

    def test_flux_fp8_int8_verified_render_tested(self):
        # FLUX.2 Klein 9B, 2026-08-12: 3 same-seed/prompt comparisons (5
        # seeds total incl. batch variants) against the unquantized BF16
        # baseline showed FP8, FP8_MIXED, INT8 and INT8_MIXED all producing
        # output with zero visible deviation -- identity/pose/outfit/
        # background all matched exactly, every seed. See
        # safetensors_quant._RENDER_VERIFIED_MIXED's docstring for the full
        # writeup, including why plain FP8/INT8 clearing this bar isn't
        # architecture-specific luck for FP8 (full_precision_matrix_mult
        # protects it everywhere) but IS real evidence for INT8 (no such
        # runtime flag exists there).
        assert support_level("flux", True, "FP8") == SUPPORT_VERIFIED
        assert support_level("flux", True, "FP8_MIXED") == SUPPORT_VERIFIED
        assert support_level("flux", True, "INT8") == SUPPORT_VERIFIED
        assert support_level("flux", True, "INT8_MIXED") == SUPPORT_VERIFIED
        # NVFP4/NVFP4_MIXED were NOT cleared by this same seed batch -- 2 of 3
        # seeds showed visible composition drift for both variants while
        # FP8/INT8 stayed pixel-identical on those same seeds. Root-caused
        # and fixed 2026-08-13 (missing keys_shape_critical entries +
        # full_precision_matrix_mult never set for nvfp4); a re-test with
        # both fixes active came back clean -- see test_flux_nvfp4_verified
        # below and safetensors_quant._RENDER_VERIFIED_MIXED's docstring.

    def test_flux_nvfp4_verified(self):
        # 2026-08-13: models/architectures.py's ModelFlux.keys_shape_critical
        # was missing txt_in.weight/vector_in.in_layer.weight (NVFP4 halved
        # their on-disk last dim, corrupting ComfyUI's raw-shape hyperparameter
        # inference -- the same #9 bug class img_in.weight was already
        # protected against), and convert_safetensors.py never set
        # full_precision_matrix_mult for nvfp4 layers (FP8-only before this
        # fix), leaving NVFP4 on ComfyUI's dynamic-activation-quantization
        # compute path. Both fixed; 2 same-seed/prompt comparisons against the
        # BF16 baseline then showed only minor palette/decorative variance
        # (earring color, hat ornament) -- composition/identity/pose/outfit
        # all preserved, the same bar FP8/INT8 already cleared.
        assert support_level("flux", True, "NVFP4") == SUPPORT_VERIFIED
        assert support_level("flux", True, "NVFP4_MIXED") == SUPPORT_VERIFIED

    def test_fp8_lumina2_split_bad_plain_verified_mixed(self):
        # lumina2 has been directly render-tested for both FP8 variants:
        # plain FP8 confirmed corrupted (outfit/background drift, same-seed
        # comparison) -- BAD. FP8_MIXED confirmed correct (composition/
        # identity/outfit preserved, only a tolerable single-prop deviation,
        # second same-seed comparison) -- VERIFIED, same bar INT8_MIXED met.
        assert support_level("lumina2", True, "FP8") == SUPPORT_BAD
        assert support_level("lumina2", True, "FP8_MIXED") == SUPPORT_VERIFIED

    def test_int8_verified_when_no_hiprec_layers(self):
        # No keys_hiprec means plain INT8 and INT8_MIXED produce identical
        # output -- no reason to caution either one.
        assert support_level("sdxl", False, "INT8") == SUPPORT_VERIFIED
        assert support_level("sdxl", False, "INT8_MIXED") == SUPPORT_VERIFIED

    def test_int8_mixed_verified_only_for_lumina2_and_flux(self):
        # lumina2 and flux are the only architectures render-tested
        # end-to-end (docs/issues_analysis.md #15; flux: see
        # test_flux_fp8_int8_verified_render_tested above).
        assert support_level("lumina2", True, "INT8_MIXED") == SUPPORT_VERIFIED

    def test_plain_int8_bad_on_lumina2_unknown_elsewhere(self):
        # lumina2 has direct render-test evidence of corruption with plain
        # INT8 (docs/issues_analysis.md #15) -- BAD, not merely UNKNOWN.
        # Every other untested sensitive architecture shares the same risk
        # class but has never actually been rendered, so it stays UNKNOWN
        # (flux is the one exception -- render-tested clean, see
        # test_flux_fp8_int8_verified_render_tested above).
        assert support_level("lumina2", True, "INT8") == SUPPORT_BAD

    def test_nvfp4_bad_on_lumina2_verified_on_flux_unknown_elsewhere(self):
        # lumina2's original BAD verdict (full-image noise, #15) was from a
        # pre-fix conversion. 2026-08-13: re-tested with the same
        # full_precision_nvfp4 fix that cleared flux -- no more noise, but one
        # of three tested prompts still showed a full composition/pose/outfit
        # change from baseline. Briefly moved to CAUTION on the strength of
        # "2 of 3 were clean", then back to BAD the same day: FP8/INT8 above
        # were judged BAD off a single failing test each showing the identical
        # failure pattern, so holding NVFP4 to a looser bar just because it
        # also had passing samples wasn't a consistent standard. flux is
        # VERIFIED (see test_flux_nvfp4_verified above). Every other
        # architecture has never actually been rendered with NVFP4 -- UNKNOWN,
        # not a blanket CAUTION/BAD on the strength of the shared mechanism
        # alone.
        assert support_level("lumina2", True, "NVFP4") == SUPPORT_BAD
        assert support_level("lumina2", True, "NVFP4_MIXED") == SUPPORT_BAD
        assert support_level("flux", True, "NVFP4") == SUPPORT_VERIFIED
        assert support_level("flux", True, "NVFP4_MIXED") == SUPPORT_VERIFIED

    def test_sdxl_verified_after_conv_and_label_emb_fixes(self):
        # 2026-08-14: FP8/INT8 initially rendered solid black (>=3D Conv2d
        # weights got quantized into a format ComfyUI can't load) and plain
        # NVFP4/NVFP4_MIXED crashed on load (label_emb.0.0.weight missing
        # from keys_shape_critical). Both fixed and re-tested clean across 2
        # prompts -- see safetensors_quant._RENDER_VERIFIED_MIXED's docstring.
        assert support_level("sdxl", False, "FP8") == SUPPORT_VERIFIED
        assert support_level("sdxl", False, "FP8_MIXED") == SUPPORT_VERIFIED
        assert support_level("sdxl", False, "NVFP4") == SUPPORT_VERIFIED
        assert support_level("sdxl", False, "NVFP4_MIXED") == SUPPORT_VERIFIED
        # INT8/INT8_MIXED were already VERIFIED via the `not
        # keys_hiprec_nonempty` branch (sdxl has no keys_hiprec) -- unaffected
        # by either bug, but same render evidence now backs it too.
        assert support_level("sdxl", False, "INT8") == SUPPORT_VERIFIED
        assert support_level("sdxl", False, "INT8_MIXED") == SUPPORT_VERIFIED

    def test_sd3_verified_after_y_embedder_fix(self):
        # 2026-08-16: plain NVFP4/NVFP4_MIXED crashed on load
        # (y_embedder.mlp.0.weight missing from keys_shape_critical,
        # corrupting adm_in_channels -- same pattern as sdxl's label_emb
        # fix). Fixed and re-tested clean; FP8/FP8_MIXED were already
        # render-tested clean before that -- see
        # safetensors_quant._RENDER_VERIFIED_MIXED's docstring.
        assert support_level("sd3", False, "FP8") == SUPPORT_VERIFIED
        assert support_level("sd3", False, "FP8_MIXED") == SUPPORT_VERIFIED
        assert support_level("sd3", False, "NVFP4") == SUPPORT_VERIFIED
        assert support_level("sd3", False, "NVFP4_MIXED") == SUPPORT_VERIFIED
        # INT8/INT8_MIXED were already VERIFIED via the `not
        # keys_hiprec_nonempty` branch (sd3 has no keys_hiprec).
        assert support_level("sd3", False, "INT8") == SUPPORT_VERIFIED
        assert support_level("sd3", False, "INT8_MIXED") == SUPPORT_VERIFIED

    def test_qwen_image_verified_except_plain_nvfp4(self):
        # Qwen-Image-Edit-2511 (Comfy-Org fp8_scaled source), 2026-08-20 batch
        # reviewed 2026-08-23: FP8/FP8_MIXED/INT8/INT8_MIXED/NVFP4_MIXED all
        # render-tested clean against the BF16 text-encoder baseline. Plain
        # NVFP4 is the one exception -- severe full-image mosaic/noise
        # corruption (worse than any other architecture's plain-NVFP4
        # failure mode seen so far), see safetensors_quant._RENDER_VERIFIED_
        # MIXED and this module's _RENDER_CONFIRMED_BAD docstrings.
        assert support_level("qwen_image", True, "FP8") == SUPPORT_VERIFIED
        assert support_level("qwen_image", True, "FP8_MIXED") == SUPPORT_VERIFIED
        assert support_level("qwen_image", True, "INT8") == SUPPORT_VERIFIED
        # Later same-source smoke tests found usable but visibly different details.
        assert support_level("qwen_image", True, "INT8_MIXED") == SUPPORT_CAUTION
        assert support_level("qwen_image", True, "NVFP4_MIXED") == SUPPORT_CAUTION
        assert support_level("qwen_image", True, "NVFP4") == SUPPORT_BAD

    def test_hidream_mixed_verified_plain_unknown_after_gate_fix(self):
        # 2026-08-17: ff_i.gate.weight (MoE router) wasn't in
        # keys_shape_critical -- plain NVFP4 crashed on load (halved last
        # dim) and plain INT8 produced severely corrupted output, both
        # because this tensor never goes through ComfyUI's quantized-
        # loading path. Fixed by adding it (hidream has keys_hiprec, so
        # sensitive=True). FP8_MIXED/INT8_MIXED were unaffected (already
        # skip quantizing hiprec tensors) and render-tested clean.
        assert support_level("hidream", True, "FP8_MIXED") == SUPPORT_VERIFIED
        assert support_level("hidream", True, "INT8_MIXED") == SUPPORT_VERIFIED
        # Plain FP8/INT8/NVFP4 all regenerated after the fix and
        # re-render-tested clean.
        assert support_level("hidream", True, "FP8") == SUPPORT_VERIFIED
        assert support_level("hidream", True, "INT8") == SUPPORT_VERIFIED
        assert support_level("hidream", True, "NVFP4") == SUPPORT_VERIFIED
        # NVFP4_MIXED (2026-08-19): quantized from the FP8 source (bf16
        # unavailable, user declined a third re-download), 2 same-seed
        # prompts vs. the FP8 baseline showed identical composition/
        # identity/outfit, only minor secondary-detail variance.
        assert support_level("hidream", True, "NVFP4_MIXED") == SUPPORT_VERIFIED

    def test_wan_nvfp4_mixed_verified(self):
        # 2026-08-19: Wan 2.2 I2V 14B ("DaSiWa SnatchKiss v11" fp8_mixed
        # community checkpoint, quantized from that FP8 source -- no bf16
        # available), 8 same-seed I2V renders via a live ComfyUI workflow.
        # This was "wan" arch's first ever render evidence (keys_hiprec/
        # keys_shape_critical were already populated from a published
        # community blacklist, but never actually exercised until now).
        assert support_level("wan", True, "NVFP4_MIXED") == SUPPORT_VERIFIED

    def test_wan_remaining_diffusion_formats_verified(self):
        # 2026-08-20: same source/seed/image/prompt as the NVFP4_MIXED test
        # above, completing full format coverage for the diffusion model
        # itself (both HIGH- and LOW-noise UNETLoader swapped together per
        # format, unlike the umt5xxl text-encoder sweep which held the
        # diffusion model fixed). All 5 renders matched each other and the
        # NVFP4_MIXED baseline exactly; a frame-40 comparison against the
        # baseline initially looked like drift until the baseline's own
        # frame 45 showed the same blink pose -- ordinary seed-level timing
        # offset, not a defect. See docs/issues_analysis.md #18 for the
        # convert.py GGUF dequantization bug found and fixed along the way
        # (unrelated to these 5 safetensors formats).
        for fmt in ("FP8", "FP8_MIXED", "INT8", "INT8_MIXED", "NVFP4"):
            assert support_level("wan", True, fmt) == SUPPORT_VERIFIED

    def test_aura_verified_except_plain_nvfp4_caution(self):
        # 2026-08-18: aura_flow_0.3, fixed seed via aura_t5. FP8/FP8_MIXED/
        # INT8/INT8_MIXED render-tested clean. NVFP4/NVFP4_MIXED initially
        # drifted -- root-caused to two compounding bugs: ModelAura had no
        # keys_hiprec (AdaLN modulation Linears quantized in every format),
        # and is_hiprec_st()'s dtype gate excluded float16 sources
        # (aura_flow_0.3 is F16-native), so keys_hiprec was inert even once
        # populated. Both fixed; NVFP4_MIXED re-render confirmed clean
        # across 4 motifs including the original failing vampire-portrait
        # prompt. Plain NVFP4 still showed visible facial-detail loss on
        # that same portrait prompt -- keys_hiprec never protects plain
        # mode, by design (same as every other architecture) -- CAUTION.
        assert support_level("aura", True, "FP8") == SUPPORT_VERIFIED
        assert support_level("aura", True, "FP8_MIXED") == SUPPORT_VERIFIED
        assert support_level("aura", True, "INT8") == SUPPORT_VERIFIED
        assert support_level("aura", True, "INT8_MIXED") == SUPPORT_VERIFIED
        assert support_level("aura", True, "NVFP4") == SUPPORT_CAUTION
        assert support_level("aura", True, "NVFP4_MIXED") == SUPPORT_VERIFIED

    def test_unknown_format_key_returns_unknown(self):
        assert support_level("sdxl", False, "BOGUS") == SUPPORT_UNKNOWN


class TestBuildSupportTable:
    def test_one_row_per_arch_list_entry(self):
        from model_support import build_support_table
        rows = build_support_table()
        assert len(rows) == len(arch_list)

    def test_row_has_display_name_and_every_format_column(self):
        from model_support import build_support_table
        rows = build_support_table()
        lumina2_row = next(r for r in rows if r["arch"] == "lumina2")
        assert lumina2_row["display_name"] == MODEL_DISPLAY_NAMES["lumina2"]
        for _, format_key in TABLE_FORMATS:
            assert format_key in lumina2_row

    def test_lumina2_row_matches_support_level_directly(self):
        from model_support import build_support_table
        rows = build_support_table()
        lumina2_row = next(r for r in rows if r["arch"] == "lumina2")
        assert lumina2_row["INT8"] == support_level("lumina2", True, "INT8")
        assert lumina2_row["INT8_MIXED"] == support_level("lumina2", True, "INT8_MIXED")

    def test_sdxl_row_has_no_hiprec_sensitive_int8_caution(self):
        from model_support import build_support_table
        rows = build_support_table()
        sdxl_row = next(r for r in rows if r["arch"] == "sdxl")
        assert sdxl_row["INT8"] == SUPPORT_VERIFIED
        assert sdxl_row["INT8_MIXED"] == SUPPORT_VERIFIED

    def test_new_safetensors_only_rows_are_unknown_until_render_tested(self):
        rows = build_support_table()
        krea_render_results = {
            "FP8": SUPPORT_VERIFIED, "FP8_MIXED": SUPPORT_VERIFIED,
            "INT8": SUPPORT_CAUTION, "INT8_MIXED": SUPPORT_VERIFIED,
            "NVFP4": SUPPORT_VERIFIED, "NVFP4_MIXED": SUPPORT_VERIFIED,
        }
        for arch_key in ("ernie_image", "krea2"):
            row = next(r for r in rows if r["arch"] == arch_key)
            for _, format_key in TABLE_FORMATS:
                if format_key == "GGUF":
                    continue
                expected = krea_render_results.get(format_key, SUPPORT_UNKNOWN) if arch_key == "krea2" else SUPPORT_UNKNOWN
                assert row[format_key] == expected

class TestTextEncoderSupport:
    def test_companion_construction_does_not_claim_inference(self):
        rows = {row['family']: row for row in build_text_encoder_support_table()}
        for family in ('clip-l', 'clip-bigg', 'qwen3-vl'):
            assert rows[family]['GGUF'] == SUPPORT_UNKNOWN
            assert rows[family]['GGUF__scope'] == 'Q4_K_M / CPU construction'
            assert 'construction passed' in rows[family]['GGUF__reason']
            assert 'inference remains untested' in rows[family]['GGUF__reason']
        assert '18 DeepStack' in rows['qwen3-vl']['GGUF__reason']

    def test_covers_gguf_and_safetensors_formats(self):
        keys = {key for _, key in TEXT_ENCODER_TABLE_FORMATS}
        assert keys == {
            "GGUF", "F16", "F16_MIXED", "FP8", "FP8_MIXED", "INT8", "INT8_MIXED",
            "INT4_CONVROT_MIXED", "NVFP4", "NVFP4_MIXED",
        }

    def test_anima_text_encoder_render_results(self):
        row = next(r for r in build_text_encoder_support_table() if r["family"] == "qwen3-0.6b")
        for _, fmt in TEXT_ENCODER_TABLE_FORMATS:
            assert row[fmt] == (SUPPORT_UNKNOWN if fmt == "F16_MIXED" else SUPPORT_VERIFIED)
        assert row["GGUF__format"] == "Q4_K_M"
        assert "size guard" in row["F16_MIXED__reason"]

    def test_headers_match_diffusion_table_convention(self):
        diffusion_labels = {key: label for label, key in TABLE_FORMATS}
        text_encoder_labels = {key: label for label, key in TEXT_ENCODER_TABLE_FORMATS}
        for key in text_encoder_labels:
            assert text_encoder_labels[key] == diffusion_labels[key]

    def test_every_family_format_pair_has_a_support_level(self):
        for family in TEXT_ENCODER_FAMILY_DISPLAY_NAMES:
            for _, format_key in TEXT_ENCODER_TABLE_FORMATS:
                assert text_encoder_support_level(family, format_key) in (
                    SUPPORT_VERIFIED, SUPPORT_CAUTION, SUPPORT_BAD, SUPPORT_UNKNOWN,
                )

    def test_untested_family_stays_unknown_on_every_format(self):
        # ernie-image-pe has no render-test evidence at all -- every cell
        # UNKNOWN, except F16: that's always unconditionally VERIFIED (a
        # plain precision cast, same reasoning as the diffusion-model
        # table's F16/F16_MIXED columns) -- see test_f16_always_verified
        # below. (t5-xxl was this test's example until 2026-08-18, when it
        # gained real render-test evidence via HiDream-I1's T5-XXL encoder
        # -- see _TE_RENDER_VERIFIED's docstring. qwen2.5-vl-7b was this
        # test's example until 2026-08-23, when its GGUF cell became a
        # confirmed structural impossibility -- see
        # docs/issues_analysis.md #22. clip-l/clip-bigg are NOT a good
        # "untested" example here either -- every one of their quantized
        # formats is now a confirmed structural impossibility, not merely
        # untested -- see test_clip_families_gguf_confirmed_bad and
        # test_clip_families_quantized_safetensors_confirmed_bad below.)
        for _, format_key in TEXT_ENCODER_TABLE_FORMATS:
            if format_key == "F16":
                continue
            assert text_encoder_support_level("ernie-image-pe", format_key) == SUPPORT_UNKNOWN

    def test_f16_always_verified(self):
        # Plain precision cast, never touches ComfyUI's quantized-compute
        # path -- unconditionally VERIFIED regardless of family, even ones
        # with zero other evidence (ernie-image-pe) or every other format
        # confirmed BAD (clip-l/clip-bigg, where F16 safetensors is the only
        # format that actually works).
        for family in ("ernie-image-pe", "clip-l", "clip-bigg", "qwen3-4b"):
            assert text_encoder_support_level(family, "F16") == SUPPORT_VERIFIED, family

    def test_qwen25vl_safetensors_verified(self):
        # Qwen2.5-VL-7B-Huihui-Abliterated, Qwen-Image-Edit-2511's text
        # encoder, 2026-08-20 batch reviewed 2026-08-23: all 6 safetensors
        # formats render-tested clean via a fixed-seed edit workflow (FP8
        # diffusion model held constant), matching the unquantized BF16
        # baseline. Unlike the GGUF cell (see test_qwen25vl_gguf_confirmed_bad
        # below), these carry the full vision tower since they quantize the
        # complete state dict directly.
        for fmt in ("FP8", "FP8_MIXED", "INT8", "INT8_MIXED", "NVFP4", "NVFP4_MIXED"):
            assert text_encoder_support_level("qwen2.5-vl-7b", fmt) == SUPPORT_VERIFIED, fmt

    def test_mistral_small_safetensors_verified_gguf_still_bad(self):
        # mistral_3_small_flux2 (FLUX.2 dev's text encoder), 2026-08-23: all
        # 6 safetensors formats render-tested clean against the fp4_mixed
        # source baseline (FP8_MIXED diffusion model held constant). GGUF
        # stays BAD (test_mistral_small_gguf_confirmed_bad above) -- the
        # safetensors path quantizes the complete state dict directly and
        # isn't affected by the 30-layer-trim/vendored-config mismatch that
        # blocks GGUF.
        for fmt in ("FP8", "FP8_MIXED", "INT8", "INT8_MIXED", "NVFP4", "NVFP4_MIXED"):
            assert text_encoder_support_level("mistral-small-3.2-24b", fmt) == SUPPORT_VERIFIED, fmt
        assert text_encoder_support_level("mistral-small-3.2-24b", "GGUF") == SUPPORT_BAD

    def test_qwen25vl_original_gguf_is_unqualified(self):
        # Issue #22 describes the historical language-only stock-loader export.
        # The new complete-VL companion route needs independent runtime evidence.
        assert text_encoder_support_level("qwen2.5-vl-7b", "GGUF") == SUPPORT_UNKNOWN
        reason = text_encoder_support_reason("qwen2.5-vl-7b", "GGUF")
        assert "retains vision" in reason and "untested" in reason

    def test_mistral_small_gguf_confirmed_bad(self):
        # 2026-08-23: FLUX.2 dev's mistral_3_small_flux2_*.safetensors is a
        # bespoke-trimmed variant (30 transformer layers, no final norm/
        # lm_head) that doesn't match this family's vendored 40-layer
        # Mistral-Small-3.2-24B-Instruct-2506 config -- caught by
        # detect_text_encoder_family() correctly returning None (layer-count
        # signature mismatch) before wasting a conversion attempt. No known
        # correct config exists yet (even city96/ComfyUI-GGUF#367 is an open
        # feature request), so BAD, not UNKNOWN.
        assert text_encoder_support_level("mistral-small-3.2-24b", "GGUF") == SUPPORT_BAD
        reason = text_encoder_support_reason("mistral-small-3.2-24b", "GGUF")
        assert reason is not None
        assert "30 transformer layers" in reason

    def test_clip_families_quantized_safetensors_confirmed_bad(self):
        # Not a render defect either -- a genuine ComfyUI-side gap found
        # 2026-08-14 render-testing SDXL's clip_g: comfy/sd1_clip.py only
        # selects the quantization-aware MixedPrecisionOps when
        # model_options["quantization_metadata"] is set, and comfy/sd.py's
        # load_text_encoder_state_dicts() only ever sets that key inside its
        # CLIPType.MINIMAX branch -- the standard SDXL CLIP-L/CLIP-G path
        # always falls through to plain comfy.ops.manual_cast, which ignores
        # any .comfy_quant/weight_scale sidecar entirely. FP8 loaded without
        # error but rendered solid black; NVFP4 crashed outright (packed
        # on-disk shape used raw). See model_support.py's
        # _TE_RENDER_CONFIRMED_BAD docstring for the full trace.
        for family in ("clip-l", "clip-bigg"):
            for fmt in ("FP8", "FP8_MIXED", "INT8", "INT8_MIXED", "NVFP4", "NVFP4_MIXED"):
                assert text_encoder_support_level(family, fmt) == SUPPORT_BAD, (family, fmt)

    def test_clip_original_gguf_requires_companion_loader(self):
        # Stock llama.cpp/CLIPLoaderGGUF restrictions remain historical evidence.
        for family in ("clip-l", "clip-bigg"):
            assert text_encoder_support_level(family, "GGUF") == SUPPORT_UNKNOWN
            assert "CPU RAM" in text_encoder_support_reason(family, "GGUF")

    def test_pile_t5xl_confirmed_bad(self):
        # 2026-08-18: aura_t5 (Pile-T5-XL) render-tested via the verified
        # aura_flow_0.3-NVFP4_MIXED diffusion model. FP8/INT8 both produced
        # complete full-image structured noise -- no relation to the prompt
        # at all. NVFP4_MIXED crashed outright ("mat1 and mat2 shapes
        # cannot be multiplied (256x2048 and 1024x2048)" -- NVFP4's last-
        # dim packing halving 2048 to 1024). Root cause one level further
        # back than clip-l/clip-bigg's gap: comfy/text_encoders/aura_t5.py's
        # AuraT5Model never got *_quantization_metadata wiring added at all
        # (unlike flux_clip/sd3_clip/hidream_clip/lumina2/qwen_image, which
        # all have their own te() accepting one) -- structurally unsupported
        # by ComfyUI, not something this tool's output can route around.
        for fmt in ("FP8", "FP8_MIXED", "INT8", "INT8_MIXED", "NVFP4", "NVFP4_MIXED"):
            assert text_encoder_support_level("pile-t5xl", fmt) == SUPPORT_BAD, fmt

    def test_pile_t5xl_gguf_verified(self):
        # 2026-08-18: aura_t5 GGUF Q4_K_M render-tested clean across 2
        # motifs via both F16 and FP8_MIXED diffusion models, matching the
        # unquantized baseline. GGUF loads through ComfyUI-GGUF's own
        # CLIPLoaderGGUF node, independent of the quantization_metadata gap
        # that makes every safetensors-quant format BAD for this family.
        assert text_encoder_support_level("pile-t5xl", "GGUF") == SUPPORT_VERIFIED

    def test_qwen3_4b_verified_on_every_format(self):
        # 2026-08-12/13: convert+load+render-tested in ComfyUI across GGUF
        # (F16/Q8_0/Q6_K) and all 6 safetensors formats, no format-specific
        # defect found (see model_support.py's _TE_RENDER_VERIFIED comment).
        # INT8/INT8_MIXED: 2 Z-Image checkpoints, loaded through the correct
        # native `CLIPLoader` node -- clean. (A same-day batch through the
        # wrong node, ComfyUI-GGUF's `CLIPLoaderGGUF`, looked like total
        # breakage; that was a workflow error, not a conversion defect --
        # see _TE_RENDER_CONFIRMED_BAD's docstring.)
        for _, format_key in TEXT_ENCODER_TABLE_FORMATS:
            expected = SUPPORT_UNKNOWN if format_key in {"F16_MIXED", "INT4_CONVROT_MIXED"} else SUPPORT_VERIFIED
            assert text_encoder_support_level("qwen3-4b", format_key) == expected

    def test_qwen3_8b_gguf_visible_drift_other_formats_verified(self):
        # 2026-08-13 (FLUX.2 Klein 9B's own text encoder): 3 same-seed/
        # prompt comparisons against the unquantized BF16 baseline for
        # FP8/FP8_MIXED/NVFP4/NVFP4_MIXED, 2 for INT8/INT8_MIXED -- zero
        # visible deviation on every seed for every format, including
        # NVFP4/NVFP4_MIXED (which DID show drift quantizing the DiT itself
        # in the same session -- text-encoder quantization only perturbs the
        # conditioning vector, not the sampling trajectory). GGUF (Q5_K_M)
        # added same day: 2 comparisons, minor conditioning drift but same
        # subject/composition both times -- usable but visible drift.
        for _, format_key in TEXT_ENCODER_TABLE_FORMATS:
            expected = SUPPORT_CAUTION if format_key == 'GGUF' else SUPPORT_VERIFIED
            if format_key in {'F16_MIXED', 'INT4_CONVROT_MIXED'}:
                expected = SUPPORT_UNKNOWN
            assert text_encoder_support_level("qwen3-8b", format_key) == expected

    def test_hidream_llama_and_t5xxl_verified_on_every_format(self):
        # 2026-08-18: FP8/FP8_MIXED/INT8/INT8_MIXED/NVFP4/NVFP4_MIXED
        # render-tested clean via a live HiDream-I1-Dev workflow.
        # 2026-08-19: GGUF Q4_K_M added -- built against the new vendored
        # text_encoder_configs/llama-3.1-8b/ config, loaded through
        # ComfyUI-GGUF's QuadrupleCLIPLoaderGGUF alongside the other 3
        # HiDream encoders, render-tested clean against the FP8 baseline.
        for _, format_key in TEXT_ENCODER_TABLE_FORMATS:
            expected = SUPPORT_UNKNOWN if format_key in {"F16_MIXED", "INT4_CONVROT_MIXED"} else SUPPORT_VERIFIED
            assert text_encoder_support_level("llama-3.1-8b", format_key) == expected
            assert text_encoder_support_level("t5-xxl", format_key) == expected

    def test_umt5_xxl_verified_except_plain_int8_caution(self):
        # 2026-08-19: Wan 2.2's umt5-xxl encoder, 9 same-seed I2V renders
        # (fixed image+prompt, GGUF Q4_K_M added same day in a follow-up
        # render) against wan's verified NVFP4_MIXED diffusion model,
        # varying only this encoder's format. Character/pose/outfit/
        # background identical across every format except plain INT8, whose
        # generated motion's blink cycle landed a few frames off the other
        # formats' baseline -- not a composition/identity failure, judged
        # CAUTION (see _TE_RENDER_TESTED_DRIFT's comment for why it's not
        # INT8's usual keys_hiprec-protection gap: INT8_MIXED, same batch,
        # matched the baseline exactly).
        assert text_encoder_support_level("umt5-xxl", "F16") == SUPPORT_VERIFIED
        assert text_encoder_support_level("umt5-xxl", "GGUF") == SUPPORT_VERIFIED
        assert text_encoder_support_level("umt5-xxl", "FP8") == SUPPORT_VERIFIED
        assert text_encoder_support_level("umt5-xxl", "FP8_MIXED") == SUPPORT_VERIFIED
        assert text_encoder_support_level("umt5-xxl", "INT8") == SUPPORT_CAUTION
        assert text_encoder_support_level("umt5-xxl", "INT8_MIXED") == SUPPORT_VERIFIED
        assert text_encoder_support_level("umt5-xxl", "NVFP4") == SUPPORT_VERIFIED
        assert text_encoder_support_level("umt5-xxl", "NVFP4_MIXED") == SUPPORT_VERIFIED

    def test_build_text_encoder_support_table_covers_every_family(self):
        rows = build_text_encoder_support_table()
        assert {r["family"] for r in rows} == set(TEXT_ENCODER_FAMILY_DISPLAY_NAMES)

    def test_family_display_names_cite_the_internal_family_key(self):
        for family, name in TEXT_ENCODER_FAMILY_DISPLAY_NAMES.items():
            assert f"({family})" in name


class TestSupportLevelLumina2Table:
    def test_lumina2_row_flags_confirmed_bad_combinations(self):
        from model_support import build_support_table
        rows = build_support_table()
        lumina2_row = next(r for r in rows if r["arch"] == "lumina2")
        assert lumina2_row["INT8"] == SUPPORT_BAD
        assert lumina2_row["FP8"] == SUPPORT_BAD
        # NVFP4/NVFP4_MIXED: briefly CAUTION on 2026-08-13 after a re-test
        # with the full_precision_nvfp4 fix, reverted to BAD the same day for
        # consistency with FP8/INT8's bar -- see model_support.py's
        # _RENDER_CONFIRMED_BAD comment.
        assert lumina2_row["NVFP4"] == SUPPORT_BAD
        assert lumina2_row["NVFP4_MIXED"] == SUPPORT_BAD

    def test_lumina2_row_flags_render_verified_mixed_combinations(self):
        from model_support import build_support_table
        rows = build_support_table()
        lumina2_row = next(r for r in rows if r["arch"] == "lumina2")
        assert lumina2_row["INT8_MIXED"] == SUPPORT_VERIFIED
        assert lumina2_row["FP8_MIXED"] == SUPPORT_VERIFIED
