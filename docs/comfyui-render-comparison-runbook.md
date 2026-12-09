# ComfyUI render comparison runbook

Use this workflow for requested model-conversion quality comparisons. A render
qualifies only the exact checkpoint, companion files, loader, workflow, settings
and seeds recorded for that run.

1. Inspect the exact installed source checkpoint and associated text encoder/VAE;
   preserve installed files and user workflows. Check that the selected output
   format has a matching loader. In particular, Krea GGUF requires the pinned
   Molbal loader; stock city96 rejects its `krea2` architecture.
2. Start from the user's matching workflow in
   `G:\ComfyUI-Easy-Install\ComfyUI\user\default\workflows`. Save a named,
   isolated comparison copy. Keep sampler, steps, CFG, dimensions, prompt,
   negative prompt, LoRAs and all other conditioning identical; change only
   model/loader and output destinations needed for each comparison.
3. Use a disposable ComfyUI profile when a required loader conflicts with the
   installed node set. The Krea route used the project-pinned Molbal loader in
   an isolated profile, leaving the normal ComfyUI installation untouched. If
   workflow-specific helper nodes are unavailable in that profile, reproduce
   their saved values with ComfyUI core nodes and record that substitution.
4. Render the source and converted variants with identical fixed seeds. Keep
   per-run settings, workflow hash, prompt/job IDs, model hashes and logs with
   the images under `I:\safetensors2GGUF\tests`; put conversion outputs under
   `I:\safetensors2GGUF\conversions`. Compare face, expression, pose, anatomy,
   framing and overall quality. Report visible differences and limit conclusions
   to the tested setup; user approval applies to the displayed images only.
5. Before removing run artifacts, preserve the measured results, hashes,
   workflow/settings, loader revision and approval/scope in tracked `docs/` and
   `data/` records. The large source models and user workflows on G: are not
   scratch artifacts and must remain untouched.

The December 2026 Krea RAW comparison used the saved 768x1344 workflow at seed
`5708343898117045` for Q5_1 and NVFP4 variants. Pixaroma latent/seed/output
helpers were replaced in the isolated profile by core nodes using the saved
values. Q4_0 used a prior 1024x1024 workflow revision and seed
`684225190733`; treat it as a separate matched pair, not the same workflow
comparison. See [the recorded qualification](krea2-raw-compression-qualification-2026-12-09.md).

This runbook records the verified procedure and known substitutions. It does
not prescribe a universal ComfyUI API/client command; use the installed
workflow's actual node graph and the current isolated-profile setup.
