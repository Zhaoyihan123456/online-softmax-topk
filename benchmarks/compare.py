"""Measure Softmax and Top-K variants with CUDA events on one GPU."""

import argparse
import csv
import json
import math
import platform
import shutil
import statistics
import subprocess
from functools import partial
from itertools import product
from pathlib import Path

import torch

from online_softmax_topk import (
    cuda_softmax,
    cuda_softmax_topk,
    cuda_topk,
    pytorch_softmax_topk,
    pytorch_topk_normalize,
)


LENGTHS = (256, 1024, 4096, 16384, 65536)
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def configurations(*, softmax_only=False, softmax_topk_only=False):
    if not softmax_topk_only:
        for dtype, rows, columns in product(("fp32", "bf16"), (16, 512), LENGTHS):
            yield "softmax", dtype, rows, columns, None
    if softmax_only:
        for columns in LENGTHS:
            yield "softmax", "fp32", 4000, columns, None
        return
    for rows, columns, k in product((1, 16, 128, 512), LENGTHS, (1, 8, 32)):
        yield "softmax_topk", "bf16", rows, columns, k
    for dtype, rows, columns, k in product(("fp16", "fp32"), (1, 512), (1024, 16384, 65536), (1, 32)):
        yield "softmax_topk", dtype, rows, columns, k
    if softmax_topk_only:
        for rows, columns, k in product((10, 4000), LENGTHS, (1, 5)):
            yield "softmax_topk", "fp32", rows, columns, k
        return
    for rows, columns, k in product((1, 512), (1024, 16384, 65536), (1, 8, 32)):
        yield "topk", "bf16", rows, columns, k


def operations(suite, logits, k):
    if suite == "softmax":
        return {
            "torch_softmax": partial(torch.softmax, logits, dim=-1, dtype=torch.float32),
            "S0": partial(cuda_softmax, logits),
            "S1": partial(cuda_softmax, logits, online=True),
        }
    if suite == "topk":
        return {"torch_topk": partial(torch_topk, logits, k), "cuda_topk": partial(cuda_topk, logits, k)}
    return {
        "P0": partial(pytorch_softmax_topk, logits, k),
        "P1": partial(pytorch_topk_normalize, logits, k),
        "C0": partial(cuda_softmax_topk, logits, k, fused=False, online=False),
        "C1": partial(cuda_softmax_topk, logits, k, fused=False, online=True),
        "F0": partial(cuda_softmax_topk, logits, k, fused=True, online=False),
        "F1": partial(cuda_softmax_topk, logits, k, fused=True, online=True),
    }


def torch_topk(logits, k):
    values, indices = torch.topk(logits, k, dim=-1)
    return values.float(), indices


def check_outputs(suite, logits, k, methods):
    x = logits.double()
    expected = x if suite == "topk" else x.softmax(dim=-1)
    stable_indices = None
    if k is not None:
        stable_indices = torch.argsort(x, dim=-1, descending=True, stable=True)[..., :k]
    tolerances = {"rtol": 2e-5, "atol": 2e-6} if suite != "topk" else {"rtol": 0, "atol": 0}
    checked = {}
    for method, operation in methods.items():
        result = operation()
        index_exact = None
        if stable_indices is None:
            values = result
            target = expected
        else:
            values, indices = result
            assert indices.dtype == torch.int64
            sorted_indices = indices.sort(dim=-1).values
            assert not (sorted_indices[..., 1:] == sorted_indices[..., :-1]).any().item(), method
            target = expected.gather(-1, indices)
            index_exact = torch.equal(indices, stable_indices)
            if method in ("P0", "P1", "torch_topk"):
                # BF16 logits can tie. Compare the selected values in rank order.
                torch.testing.assert_close(target, expected.gather(-1, stable_indices), **tolerances)
            else:
                assert index_exact, method
        assert values.dtype == torch.float32
        torch.testing.assert_close(values.double(), target, **tolerances)
        checked[method] = {
            "max_abs_error": (values.double() - target).abs().amax().item(),
            "index_exact": index_exact,
        }
    return checked


def measure(operation, event_pairs, warmup, repeats):
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()

    for start, end in event_pairs:
        start.record()
        for _ in range(repeats):
            operation()
        end.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(end) * 1000 / repeats for start, end in event_pairs]

    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = operation()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    tensors = result if isinstance(result, tuple) else (result,)
    output_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
    return samples, peak, output_bytes


def environment(args):
    properties = torch.cuda.get_device_properties(0)
    info = {
        "gpu": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "sm_count": properties.multi_processor_count,
        "memory_bytes": properties.total_memory,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "seed": args.seed,
        "warmup": args.warmup,
        "samples": args.samples,
        "calls_per_sample": args.calls_per_sample,
        "metric": "CUDA-event GPU elapsed time per call, averaged within each sample",
    }
    for command, flag, key in (("nvidia-smi", "-q", "nvidia_smi"), ("nvcc", "--version", "nvcc")):
        if shutil.which(command):
            info[key] = subprocess.run([command, flag], capture_output=True, text=True, check=False).stdout
    return info


@torch.inference_mode()
def run(args):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("the benchmark requires exactly one visible GPU")

    args.output.mkdir(parents=True, exist_ok=True)
    env = environment(args)
    (args.output / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    torch.manual_seed(args.seed)
    event_pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                   for _ in range(args.samples)]
    for start, end in event_pairs:
        start.record()
        end.record()
    torch.cuda.synchronize()

    fields = [
        "suite", "dtype", "M", "N", "k", "method", "gpu", "p50_us", "p95_us", "samples",
        "calls_per_sample", "input_bytes", "output_bytes", "peak_extra_bytes", "elements_per_s",
        "effective_gb_per_s", "max_abs_error", "index_exact", "speedup_vs_baseline",
        "speedup_vs_P1", "speedup_vs_C0", "status",
    ]
    with (args.output / "summary.csv").open("w", newline="") as summary, (
        args.output / "samples.jsonl"
    ).open("w") as raw:
        writer = csv.DictWriter(summary, fieldnames=fields)
        writer.writeheader()
        cases = configurations(softmax_only=args.softmax_only, softmax_topk_only=args.softmax_topk_only)
        for case_id, (suite, dtype, rows, columns, k) in enumerate(cases):
            logits = torch.randn(rows, columns, device="cuda", dtype=DTYPES[dtype])
            input_bytes = logits.numel() * logits.element_size()
            methods = operations(suite, logits, k)
            checks = check_outputs(suite, logits, k, methods)
            results = {}
            names = list(methods)
            shift = case_id % len(names)
            for method in names[shift:] + names[:shift]:
                samples, peak, output_bytes = measure(
                    methods[method], event_pairs, args.warmup, args.calls_per_sample
                )
                if min(samples) <= 0:
                    raise RuntimeError("nonpositive CUDA event sample")
                median = statistics.median(samples)
                case = {"suite": suite, "dtype": dtype, "M": rows, "N": columns, "k": k, "method": method}
                raw.write(json.dumps(dict(case, sample_us=samples)) + "\n")
                raw.flush()
                results[method] = dict(
                    case, gpu=env["gpu"], p50_us=median, p95_us=sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
                    samples=len(samples), calls_per_sample=args.calls_per_sample,
                    input_bytes=input_bytes, output_bytes=output_bytes, peak_extra_bytes=peak,
                    elements_per_s=rows * columns * 1e6 / median,
                    effective_gb_per_s=(input_bytes + output_bytes) / (1000 * median),
                    status="ok", **checks[method],
                )
            for method in names:
                result = results[method]
                median = result["p50_us"]
                result["speedup_vs_baseline"] = results[names[0]]["p50_us"] / median
                for baseline in ("P1", "C0"):
                    if baseline in results:
                        result[f"speedup_vs_{baseline}"] = results[baseline]["p50_us"] / median
                writer.writerow(result)
            summary.flush()
            print(f"{suite} {dtype} M={rows} N={columns} k={k} finished", flush=True)
            del methods, logits
    print("Comparison complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--softmax-only", action="store_true", help="Run S0/S1 with the original shapes and FP32 M=4000.")
    suites.add_argument(
        "--softmax-topk-only", action="store_true",
        help="Run the original Softmax + Top-K shapes and add FP32 M=10/4000 with k=1/5.",
    )
    parser.add_argument("--seed", type=int, default=1212)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--calls-per-sample", type=int, default=5)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.calls_per_sample) < 1:
        parser.error("warmup, samples and calls per sample must be positive")
    run(args)


if __name__ == "__main__":
    main()
