# Krea 2 RAW BF16 versus Molbal Q4_0

The I: paths below are historical run locations. The user requested removal of
the remaining Krea-specific test directory and conversion outputs after this
documentation is pushed.

Date: 2026-12-08. This is one same-seed diagnostic pair, not broad quality
qualification.

## Inputs and run

- Diffusion source: `G:\ComfyUI-Easy-Install\ComfyUI\models\diffusion_models\Krea 2 - Base\krea2_raw_bf16.safetensors`.
- Source metadata identifies Krea 2 RAW BF16; SHA-256
  `f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7`.
- Q4_0 GGUF: `I:\safetensors2GGUF\conversions\krea2_raw_bf16_q4_0_2026-12-08.gguf`,
  8,316,720,160 bytes, 430 tensors, SHA-256
  `c177e02747b4d1b7c7a1de0a659af595c0575375ed4d0f0445ee43bb3e2e2c74`.
  Export/readback used the project-owned
  Molbal source pinned at `5a0a3ffa0e3eae5c6af8b0b981b660a24d5fbc04`.
- Isolated ComfyUI 0.45.0, Torch 2.9.1+cu130, RTX 5080 16 GB; only pinned
  Molbal `ComfyUI-GGUF` custom node was enabled. The ordinary installed city96
  node tree was not changed.
- Both runs used Huihui-Qwen3-4B-VL (`CLIP type krea2`), installed Krea/Qwen
  Image VAE, 1024x1024, Euler/simple, 52 steps, CFG 3.5, denoise 1, same prompt
  and seed `684225190733`, no LoRA. Source used native `UNETLoader`; Q4_0 used
  Molbal `UnetLoaderGGUF`.
- BF16 execution: 145.4 seconds. Q4_0 execution: 155.41 seconds. These are
  single-run wall times, not a performance benchmark.

Prompt: “A gorgeous adult woman leaning against a motel doorway at night, full
body, both hands visible, wearing a short black dress made of reflective rubber
and heels, neon sign glowing behind her, wet pavement reflections, smoky
cinematic atmosphere, sultry expression, dark noir sensuality, realistic skin,
premium cover art, masterpiece.”

## Result

Both outputs show the requested adult subject, motel setting and reflective
black dress. Both also contain severe shared mosaic/raster artifacts. The Q4_0
image visibly changes pose and framing compared with BF16. The pair does not
support a fidelity approval; the artifact in the reference itself makes this
workflow unsuitable for judging quantization quality. Do not extrapolate this
single seed to all Krea RAW outputs.

## Images and runtime records

- BF16: `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_RAW_BF16__seed_684225190733_00001_.png`
- Q4_0: `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08\output\Krea2_RAW_Q4_0__seed_684225190733_00001_.png`
- Image SHA-256: BF16 `bd004554622e561810455fded0bcb46a8c961a6ae7a838351aaf32a937cc7b10`;
  Q4_0 `b70fc9c2f4338419af7883f63e238bd3308209bd9b50fdd4073dc512a3a0d783`.
- Run/API records, script, isolated server logs and disposable model copy are
  retained in `I:\safetensors2GGUF\tests\krea2-raw-molbal-2026-12-08`.
- Prompt IDs: BF16 `699c3aa1-a7ae-48d7-9f5d-f24c20539dda`; Q4_0
  `26c5f5cc-d5cc-4860-b341-fe0a7652598f`. Both completed successfully.

No installed model, normal ComfyUI custom node or source workflow was modified.

## Artifact cleanup

Comparison PNGs were removed on 2026-12-08 at the user's request; only the BF16 reference PNG was retained. The settings, prompt IDs, hashes and visual findings above remain the run record.
