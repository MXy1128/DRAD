"""Timing and THOP profiling for the pandapower comparison."""
import contextlib
import time

import torch
from torch import nn


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def clock(device):
    sync(device)
    return time.perf_counter()


def measure_inference(logger, model, inputs, name, forward=None):
    device = inputs.device
    if model is None:
        params = None
    else:
        model.eval()
        params = sum(parameter.numel() for parameter in model.parameters()) / 1e6
    forward = model if forward is None else forward
    with torch.inference_mode():
        for _ in range(3):
            forward(inputs)
        started = clock(device)
        repeats = 20
        for _ in range(repeats):
            forward(inputs)
        latency = (clock(device) - started) * 1000 / repeats
    logger.info("%s input_shape=%s parameters_M=%s single_window_latency_ms=%.6f repeats=%d device=%s",
                name, tuple(inputs.shape), params if params is not None else "N/A", latency, repeats, device)
    if model is None:
        logger.info("%s THOP_MACs=N/A FLOPs_2xMACs=N/A (classical estimator)", name)
        return

    class Forward(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, x):
            return forward(x)

    # THOP hooks may otherwise remain attached if an unsupported operation raises.
    hooks = {module: set(module._forward_hooks) for module in model.modules()}
    buffers = {module: set(module._buffers) for module in model.modules()}
    try:
        from thop import profile
        with torch.inference_mode(), contextlib.redirect_stdout(None):
            macs, _ = profile(Forward(), inputs=(inputs,), verbose=False)
        logger.info("%s THOP_MACs=%.0f FLOPs_2xMACs=%.0f (supported operators)", name, macs, 2 * macs)
    except Exception as exc:
        logger.warning("%s THOP_MACs=N/A FLOPs_2xMACs=N/A reason=%s", name, exc)
    finally:
        for module in model.modules():
            for key in set(module._forward_hooks) - hooks[module]:
                module._forward_hooks.pop(key)
            for key in set(module._buffers) - buffers[module]:
                module._buffers.pop(key)
