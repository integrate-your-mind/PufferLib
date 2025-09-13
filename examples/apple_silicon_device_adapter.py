from contextlib import nullcontext
from dataclasses import dataclass
import os, torch

@dataclass(frozen=True)
class DeviceCfg:
    device: torch.device
    use_amp: bool
    amp_dtype: torch.dtype | None


def detect_device() -> DeviceCfg:
    override = os.environ.get("DEVICE", "").strip().lower()
    if override:
        return _cfg_for(torch.device(override))
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return _cfg_for(torch.device("mps"))
    if torch.cuda.is_available():
        return _cfg_for(torch.device("cuda"))
    return _cfg_for(torch.device("cpu"))


def _cfg_for(dev: torch.device) -> DeviceCfg:
    if dev.type == "cuda":
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
        amp_dtype = torch.bfloat16 if _cuda_supports_bf16() else torch.float16
        return DeviceCfg(dev, True, amp_dtype)
    if dev.type == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return DeviceCfg(dev, False, None)
    return DeviceCfg(dev, False, None)


def autocast(cfg: DeviceCfg):
    if cfg.use_amp and cfg.device.type == "cuda":
        return torch.cuda.amp.autocast(dtype=cfg.amp_dtype)
    return nullcontext()


class Scaler:
    def __init__(self, enabled: bool):
        self._enabled = enabled
        self._scaler = torch.cuda.amp.GradScaler(enabled=enabled) if enabled else None

    def scale(self, loss):
        return self._scaler.scale(loss) if self._enabled else loss

    def step(self, opt):
        if self._enabled:
            self._scaler.step(opt)
        else:
            opt.step()

    def update(self):
        if self._enabled:
            self._scaler.update()


def _cuda_supports_bf16() -> bool:
    try:
        maj, _ = torch.cuda.get_device_capability()
        return maj >= 8
    except Exception:
        return False
