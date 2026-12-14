"""Row-wise CUDA Softmax and Top-K variants."""

from functools import cache
from importlib import import_module

import torch

from .reference import (
    TensorPair,
    pytorch_softmax_topk,
    pytorch_topk_normalize,
    reference_topk,
    validate_logits,
)

__all__ = [
    "cuda_softmax",
    "cuda_topk",
    "cuda_softmax_topk",
    "pytorch_softmax_topk",
    "pytorch_topk_normalize",
    "reference_topk",
]


def cuda_softmax(logits: torch.Tensor, *, online: bool = False) -> torch.Tensor:
    """Compute full-row float32 probabilities with a CUDA Softmax kernel."""
    _validate_cuda(logits)
    return _extension().softmax(logits, online)


def cuda_topk(logits: torch.Tensor, k: int) -> TensorPair:
    """Select logits using descending value and ascending index as the tie rule."""
    _validate_cuda(logits, k)
    if k <= 32:
        return _extension().topk(logits, k)
    indices = torch.argsort(logits, dim=-1, descending=True, stable=True)[..., :k].contiguous()
    return logits.gather(-1, indices).float(), indices


def cuda_softmax_topk(
    logits: torch.Tensor, k: int, *, online: bool = True, fused: bool = True
) -> TensorPair:
    """Return the selected indices and their probabilities under full-row Softmax."""
    _validate_cuda(logits, k)
    if fused and k <= 32:
        return _extension().fused(logits, k, online)
    probabilities = cuda_softmax(logits, online=online)
    _, indices = cuda_topk(logits, k)
    return probabilities.gather(-1, indices), indices


@cache
def _extension():
    try:
        return import_module("._cuda", __name__)
    except ImportError as exc:
        raise RuntimeError("CUDA extension unavailable. Build with python setup.py build_ext --inplace.") from exc


def _validate_cuda(logits: torch.Tensor, k: int | None = None) -> None:
    validate_logits(logits, k)
    if not logits.is_cuda:
        raise ValueError("this implementation requires CUDA logits")
