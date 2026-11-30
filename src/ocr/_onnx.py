"""ONNX Runtime sessions and the ImageNet normalisation the Paddle models expect."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

ort.set_default_logger_severity(3)


def session(path: Path | str, threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def imagenet_chw(img_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> normalised float32 3xHxW (Paddle models are trained on BGR input)."""
    x = img_bgr.astype(np.float32) * (1 / 255.0)
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
