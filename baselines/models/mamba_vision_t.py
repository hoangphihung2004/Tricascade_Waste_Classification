import importlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn

from .mambavision import mamba_vision as mv_mod
from .mambavision.mamba_vision import mamba_vision_T

logger = logging.getLogger(__name__)

_MAMBA_SSM_CHECKED = False


def _ensure_mamba_ssm_cuda() -> None:
    """
    Automatically build & install mamba-ssm from GitHub (state-spaces/mamba) once per
    Linux CUDA session when MambaVisionT is selected and mamba_ssm is not yet installed.
    Falls back gracefully to pure-PyTorch _selective_scan_ref if the build fails.
    """
    global _MAMBA_SSM_CHECKED
    if _MAMBA_SSM_CHECKED:
        return
    _MAMBA_SSM_CHECKED = True

    try:
        import selective_scan_cuda  # noqa: F401
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

        mv_mod.selective_scan_fn = selective_scan_fn
        logger.info("mamba-ssm CUDA kernel (selective_scan_cuda) detected and active for MambaVisionT.")
        return
    except ImportError:
        pass

    if platform.system().lower() != "linux" or not torch.cuda.is_available():
        logger.info("Non-Linux or CPU environment detected: using pure-PyTorch _selective_scan_ref for MambaVisionT.")
        return

    logger.info("==================================================")
    logger.info("mamba-ssm not found. Auto-building mamba-ssm CUDA kernel from GitHub (state-spaces/mamba)...")
    logger.info("==================================================")

    build_dir = os.path.join(tempfile.gettempdir(), "mamba_ssm_build")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "ninja", "packaging"],
            check=True,
        )

        if os.path.exists(build_dir):
            shutil.rmtree(build_dir, ignore_errors=True)

        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/state-spaces/mamba.git", build_dir],
            check=True,
        )

        major, minor = torch.cuda.get_device_capability(0)
        arch = os.environ.get("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        max_jobs = os.environ.get("MAX_JOBS", str(min(8, os.cpu_count() or 4)))

        env = os.environ.copy()
        env["TORCH_CUDA_ARCH_LIST"] = arch
        env["MAX_JOBS"] = max_jobs
        env["MAMBA_FORCE_BUILD"] = "TRUE"
        env["MAMBA_KEEP_CUDA_BUILD"] = "TRUE"

        # Locate CUDA 13 CCCL headers (nv/target) moved under nvidia/cu13/include/cccl
        cccl_candidates = [
            os.path.join(p, "nvidia", "cu13", "include", "cccl")
            for p in sys.path
            if p
        ] + [
            "/usr/local/cuda/include/cccl",
            "/usr/local/cuda-13.0/include/cccl",
        ]
        cccl_dirs = list(dict.fromkeys(d for d in cccl_candidates if os.path.isdir(d)))
        nvcc_flags = env.get("NVCC_APPEND_FLAGS", "--allow-unsupported-compiler")
        for d in cccl_dirs:
            if f"-I{d}" not in nvcc_flags:
                nvcc_flags = f"{nvcc_flags} -I{d}".strip()
        env["NVCC_APPEND_FLAGS"] = nvcc_flags
        if cccl_dirs:
            extra_inc = ":".join(cccl_dirs)
            env["CPLUS_INCLUDE_PATH"] = f"{extra_inc}:{env['CPLUS_INCLUDE_PATH']}" if env.get("CPLUS_INCLUDE_PATH") else extra_inc
            env["CPATH"] = f"{extra_inc}:{env['CPATH']}" if env.get("CPATH") else extra_inc
            logger.info(f"Added CUDA 13 CCCL include path(s): {cccl_dirs}")

        logger.info(f"Compiling mamba-ssm for TORCH_CUDA_ARCH_LIST='{arch}' with MAX_JOBS={max_jobs}...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                ".",
                "--no-build-isolation",
                "--no-deps",
                "--force-reinstall",
            ],
            cwd=build_dir,
            env=env,
            check=True,
        )

        importlib.invalidate_caches()
        import selective_scan_cuda  # noqa: F401
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

        mv_mod.selective_scan_fn = selective_scan_fn
        logger.info(f"mamba-ssm CUDA kernel (selective_scan_cuda) installed and activated: {selective_scan_fn}")
    except Exception as exc:
        mv_mod.selective_scan_fn = mv_mod._selective_scan_ref
        logger.warning(
            f"Auto-build of selective_scan_cuda failed ({exc}). "
            "Falling back to pure-PyTorch _selective_scan_ref for MambaVisionT."
        )
    finally:
        if os.path.exists(build_dir):
            shutil.rmtree(build_dir, ignore_errors=True)


class MambaVisionT(nn.Module):
    """
    NVIDIA MambaVision-T (CVPR 2025) hybrid Mamba + Self-Attention image classifier.
    Auto-installs mamba-ssm CUDA kernel on Linux CUDA when selected; falls back
    gracefully to pure-PyTorch _selective_scan_ref if CUDA build is unavailable.
    """

    def __init__(self, classes_num: int = 36, pretrained: bool = True) -> None:
        super().__init__()
        _ensure_mamba_ssm_cuda()
        cache_path = os.path.join(tempfile.gettempdir(), "mamba_vision_T.pth.tar")
        self.model = mamba_vision_T(pretrained=pretrained, model_path=cache_path)
        if hasattr(self.model, "head") and isinstance(self.model.head, nn.Linear):
            self.model.head = nn.Linear(self.model.head.in_features, classes_num)
        else:
            raise AttributeError("Expected Linear 'head' on MambaVision-T model.")
        self.model_name = "mamba_vision_t"

    def get_name(self) -> str:
        return self.model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
