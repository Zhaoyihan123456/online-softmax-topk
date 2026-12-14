import pytest
import torch

from online_softmax_topk import (
    cuda_softmax,
    cuda_softmax_topk,
    cuda_topk,
    pytorch_softmax_topk,
    pytorch_topk_normalize,
    reference_topk,
)


DTYPES = (torch.float32, torch.float16, torch.bfloat16)
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


def assert_matches_reference(x: torch.Tensor, k: int, result: tuple[torch.Tensor, torch.Tensor]) -> None:
    probabilities, indices = result
    expected, expected_indices = reference_topk(x, k)
    assert probabilities.dtype == torch.float32
    assert indices.dtype == torch.int64
    assert probabilities.device == indices.device == x.device
    torch.testing.assert_close(indices, expected_indices, atol=0, rtol=0)
    torch.testing.assert_close(probabilities.double(), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("baseline", (pytorch_softmax_topk, pytorch_topk_normalize))
def test_pytorch_baselines(dtype, baseline):
    x = torch.tensor([[3.0, -1.0, 1.0, 0.25], [-4.0, 4.0, 1.0, 2.0]], dtype=dtype)
    assert_matches_reference(x, 2, baseline(x, 2))


def test_full_row_denominator_and_ties():
    x = torch.tensor([[0.0, -0.0, 0.0, 0.0], [1e20, 1e20, 1e20, 1e20]])
    probabilities, indices = reference_topk(x, 2)
    torch.testing.assert_close(probabilities, torch.full((2, 2), 0.25, dtype=torch.float64))
    assert indices.tolist() == [[0, 1], [0, 1]]
    for baseline in (pytorch_softmax_topk, pytorch_topk_normalize):
        values, _ = baseline(x, 2)
        torch.testing.assert_close(values, probabilities.float())


@pytest.mark.parametrize("k", [0, -1, 5, True])
@pytest.mark.parametrize("baseline", [reference_topk, pytorch_softmax_topk, pytorch_topk_normalize])
def test_invalid_k(k, baseline):
    with pytest.raises(ValueError):
        baseline(torch.zeros(1, 4), k)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("columns", [1, 17, 511, 512, 513, 1025, 8193, 65536])
def test_cuda_softmax(dtype, columns):
    x = torch.randn(3, columns, device="cuda", dtype=dtype)
    x[0].mul_(20.0)
    x[1].fill_(-100.0)
    expected = x.double().softmax(dim=-1)
    for online in (False, True):
        output = cuda_softmax(x, online=online)
        assert output.dtype == torch.float32
        torch.testing.assert_close(output.double(), expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(output.sum(dim=-1), torch.ones(3, device="cuda"))


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("columns,k", [
    (1, 1), (5, 5), (17, 17), (255, 1), (511, 4), (512, 8), (513, 32),
    (1025, 5), (1025, 16), (4096, 3), (8193, 8), (1025, 128), (65536, 32),
])
def test_cuda_selection(dtype, columns, k):
    x = torch.randn(3, columns, dtype=dtype, device="cuda")
    x[1].fill_(-100)
    x[2, ::max(1, columns // 8)] = 50
    if columns > 512:
        x[2, 510:513] = 50
    _, expected_indices = reference_topk(x, k)
    values, indices = cuda_topk(x, k)
    torch.testing.assert_close(indices, expected_indices, atol=0, rtol=0)
    torch.testing.assert_close(values, x.float().gather(-1, indices), atol=0, rtol=0)
    for fused in (False, True):
        for online in (False, True):
            assert_matches_reference(x, k, cuda_softmax_topk(x, k, online=online, fused=fused))


@requires_cuda
def test_cuda_ties_signed_zero_and_extreme_finite_values():
    x = torch.tensor([
        [0.0, -0.0, 0.0, -0.0, -1.0],
        [3e38, -3e38, 3e38, 0.0, 10.0],
        [-3e38, -3e38, -3e38, -3e38, -3e38],
    ], device="cuda")
    for k in (1, 3, 5):
        for online in (False, True):
            assert_matches_reference(x, k, cuda_softmax_topk(x, k, online=online))


@requires_cuda
def test_cuda_current_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.arange(513, device="cuda", dtype=torch.float32).reshape(1, -1)
        values, indices = cuda_softmax_topk(x, 4)
        stream.synchronize()
        assert indices.tolist() == [[512, 511, 510, 509]]
        assert_matches_reference(x, 4, (values, indices))


@pytest.mark.parametrize("logits", [
    torch.zeros(2, 4, dtype=torch.float64),
    torch.zeros(2, 4).T,
    torch.zeros(1, 0),
    torch.zeros(4),
])
def test_input_contract(logits):
    with pytest.raises((TypeError, ValueError)):
        reference_topk(logits, 1)
