# TensorScope open-source distribution

- Keep the real Block 00 preview as the default. Its scope is 295 tensors/views,
  1024 tokens, batch 1, BF16 with actual FP32 intermediate tensors retained.
- Keep complete Qwen3-0.6B weights and generated full snapshots as user assets,
  outside the tracked preview. Preserve fixed revisions and hashes.
- Viewing is offline and bounded; the viewer process must not import torch or
  initiate inference. Explicit GUI jobs perform model preparation and capture.
- Expose ordinary user operations in the GUI. Keep prebuilt `web/` available.
- Do not include Python installation caches or `node_modules` in distributions.
  Runtime dependencies are private to `.runtime/`; development tools remain optional.
- Model and dataset subsets retain their upstream licenses and attribution.
- Validate numerical fidelity, resource bounds, and GUI workflows. Record release
  validation facts in `reports/` without workstation-specific paths.
