import copy
import logging
import time
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def profile_model_complexity(
    model: nn.Module,
    device: torch.device,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
) -> Dict[str, float]:
    """
    Compute model Parameters (M), GFLOPs (1 MAC = 2 FLOPs via thop.profile),
    and parameter+buffer memory footprint (MB).

    Profiling runs on a deepcopy of the model so thop's total_ops/total_params
    buffers never pollute the live model's state_dict.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_m = total_params / 1e6
    trainable_params_m = trainable_params / 1e6

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    model_size_mb = (param_bytes + buffer_bytes) / (1024 ** 2)

    gflops = float("nan")
    try:
        from thop import profile

        profile_model = copy.deepcopy(model).to(device)
        profile_model.eval()
        dummy_input = torch.randn(*input_shape, device=device)

        with torch.no_grad():
            macs, _ = profile(profile_model, inputs=(dummy_input,), verbose=False)

        # 1 MAC = 2 FLOPs
        flops = macs * 2
        gflops = float(flops / 1e9)
        del profile_model, dummy_input
        if device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:
        logger.warning(f"Could not compute GFLOPs via thop.profile: {exc}")

    logger.info("==================================================")
    logger.info("MODEL COMPLEXITY PROFILE:")
    logger.info(f"  - Total Params:     {params_m:.2f} M ({total_params:,})")
    logger.info(f"  - Trainable Params: {trainable_params_m:.2f} M ({trainable_params:,})")
    logger.info(f"  - FLOPs:            {gflops:.2f} GFLOPs")
    logger.info(f"  - Model Size:       {model_size_mb:.2f} MB")
    logger.info("==================================================")

    return {
        "total_params": float(total_params),
        "trainable_params": float(trainable_params),
        "params_m": float(params_m),
        "trainable_params_m": float(trainable_params_m),
        "gflops": float(gflops),
        "model_size_mb": float(model_size_mb),
    }


class InferenceTimer:
    """Measure single-sample inference latency (ms/sample) and throughput (FPS) with GPU warm-up."""

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device

    def measure_latency_per_sample(
        self,
        input_shape: Tuple[int, ...] = (1, 3, 224, 224),
        warm_up_steps: int = 10,
        num_steps: int = 50,
    ) -> Tuple[float, float]:
        dummy_input = torch.randn(*input_shape, device=self.device)
        self.model.eval()
        is_cuda = self.device.type == "cuda"

        logger.info(f"Starting warm-up ({warm_up_steps} steps) on {self.device}...")
        with torch.no_grad():
            for _ in range(warm_up_steps):
                _ = self.model(dummy_input)
                if is_cuda:
                    torch.cuda.synchronize()

        logger.info(f"Measuring average inference latency over {num_steps} steps...")
        if is_cuda:
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        with torch.no_grad():
            for _ in range(num_steps):
                _ = self.model(dummy_input)
                if is_cuda:
                    torch.cuda.synchronize()
        end_time = time.perf_counter()

        total_seconds = end_time - start_time
        latency_ms = (total_seconds / num_steps) * 1000.0
        throughput_fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0

        logger.info("==================================================")
        logger.info("INFERENCE LATENCY REPORT:")
        logger.info(f"  - Device:                   {self.device}")
        logger.info(f"  - Avg Latency / sample:     {latency_ms:.3f} ms")
        logger.info(f"  - Throughput:               {throughput_fps:.1f} samples/sec (FPS)")
        logger.info("==================================================")
        return latency_ms, throughput_fps
