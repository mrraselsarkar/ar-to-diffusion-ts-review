"""Shared CUDA check of the audit scripts (gpu-compute rule): fails loudly without a CUDA GPU."""
import time

import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required (gpu-compute rule); check the driver and the .venv torch build")
DEVICE = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def env_info(t0):
    """Device name, torch and CUDA versions and wall time since t0 (time.time())."""
    return {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "wall_time_s": round(time.time() - t0, 2)}
