"""PyTorch baselines and a deterministic float64 reference."""

import torch

TensorPair = tuple[torch.Tensor, torch.Tensor]
INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def validate_logits(logits: torch.Tensor, k: int | None = None) -> None:
    """Check the shared input contract without synchronizing a CUDA stream."""
    if logits.ndim != 2 or min(logits.shape) == 0 or not logits.is_contiguous():
        raise ValueError("logits must be a nonempty contiguous [rows, columns] tensor")
    if logits.dtype not in INPUT_DTYPES:
        raise TypeError("logits must have dtype float16, bfloat16, or float32")
    if k is not None and (type(k) is not int or not 1 <= k <= logits.shape[1]):
        raise ValueError("k must be an integer in [1, columns]")


def reference_topk(logits: torch.Tensor, k: int) -> TensorPair:
    """Return float64 probabilities and indices ordered by (-logit, index)."""
    validate_logits(logits, k)
    x = logits.to(torch.float64)
    indices = torch.argsort(x, dim=-1, descending=True, stable=True)[..., :k].contiguous()
    return torch.softmax(x, dim=-1).gather(-1, indices), indices


def pytorch_softmax_topk(logits: torch.Tensor, k: int) -> TensorPair:
    """Materialize float32 Softmax probabilities and then run PyTorch Top-K."""
    validate_logits(logits, k)
    probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
    return torch.topk(probabilities, k, dim=-1)


def pytorch_topk_normalize(logits: torch.Tensor, k: int) -> TensorPair:
    """Select logits first, then normalize them against the original full row."""
    validate_logits(logits, k)
    selected, indices = torch.topk(logits, k, dim=-1)
    x = logits.float()
    maximum = x.amax(dim=-1, keepdim=True)
    normalizer = (x - maximum).exp().sum(dim=-1, keepdim=True)
    return (selected.float() - maximum).exp() / normalizer, indices
