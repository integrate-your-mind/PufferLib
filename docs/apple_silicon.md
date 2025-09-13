# Apple Silicon (MPS) — Quick Guide

This guide shows how to run PufferLib-based training on Apple Silicon (M-series)
with PyTorch MPS, without touching library internals. The same script runs on
CUDA and CPU by toggling a `DEVICE` environment variable.

Key points
- Prefer FP32 on MPS for RL stability.
- Set `PYTORCH_ENABLE_MPS_FALLBACK=1` so unsupported ops fall back to CPU.
- Use Python `spawn` start method for multiprocessing on macOS.
- Keep env workers on CPU; keep the model and rollout buffers on MPS.

Minimal device adapter (example)
See `examples/apple_silicon_device_adapter.py` for a tiny adapter with:
- device detection (MPS → CUDA → CPU with `DEVICE` override),
- AMP on CUDA (bf16/FP16), disabled on MPS,
- TF32/cuDNN autotune on CUDA.

Recommended flags
```bash
# One-time in your shell profile if needed
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Multiprocessing
- Use `spawn` on macOS: `torch.multiprocessing.set_start_method('spawn', force=True)`
- Prefer PufferLib's multiprocessing vector backend; avoid `fork` on macOS.

Troubleshooting
- If a kernel falls back frequently, profile which op triggers CPU and adjust batch size.
- Ensure you’re on a recent PyTorch with MPS fixes.
