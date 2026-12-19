# Krea 2 RAW safetensors follow-up

On 2026-12-19 the user approved the F16 and INT4 ConvRot Mixed diffusion
renders against a new BF16 reference. This closes the three open RAW diffusion
cells from the [December 9 qualification](krea2-raw-compression-qualification-2026-12-09.md).
The result applies to this RAW checkpoint, workflow and seed.

| Format | File bytes | Storage change vs BF16 | ComfyUI time | Outcome |
| --- | ---: | ---: | ---: | --- |
| BF16 original | 26,283,332,608 | Reference | 84.57 s | Rendered |
| F16 | 25,640,193,208 | 2.45% smaller | 129.45 s | User approved |
| INT4 ConvRot Mixed | 8,057,512,560 | 69.34% smaller | 52.59 s | User approved |
| F16 Mixed | 26,283,336,192 | 3,584 bytes larger | — | Rejected before publication by the size guard |

F16 closely matches the BF16 motif. INT4 ConvRot Mixed retains the subject,
expression and pose, with changes to corset details, props and foreground
framing. Render times describe this serial run and its cache state.

The source was `krea2_raw_bf16.safetensors`. The isolated ComfyUI 0.45.0
instance used Kitchen 0.2.41 and an RTX 5080. All images used the installed
Huihui Qwen3-VL-4B with CLIPLoader type `krea2` and
`krea2RealVae_v10.safetensors`. The saved `Krea 2 - Testing WF.json`
matched the December 9 SHA-256. Core nodes reproduced the saved Pixaroma
resolution and seed and replaced the output helper. The run used 768×1344,
seed `5708343898117045`, 25 steps, CFG 3.5, `er_sde` with `beta`,
AuraFlow shift 4, flow sampling and denoise 1.

The [machine-readable record](../data/krea2-raw-safetensors-followup-2026-12-19.json)
contains the job IDs and hashes. The original renders, comparison image,
workflow copy, API prompts and ComfyUI log are in
`I:\safetensors2GGUF\tests\krea2-raw-missing-formats-2026-12-19`.
