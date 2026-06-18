#!/usr/bin/env python3
"""Benchmark PyTorch GEMMs and plot them on an NVIDIA A100 roofline.

The benchmark reports sustained GEMM performance for several PyTorch CUDA
paths, writes a CSV file, and saves a roofline plot. It is intended to run on
an A100, but it will still run on other CUDA GPUs and label the plot with the
A100 reference roofline.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import statistics
from pathlib import Path
from typing import Iterable

import torch


try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover - exercised by users locally.
    raise SystemExit(
        "matplotlib is required for plotting. Install it with: pip install matplotlib"
    ) from exc


BYTES_PER_ELEMENT = {
    torch.float32: 4,
    torch.float16: 2,
    torch.bfloat16: 2,
}


@dataclasses.dataclass(frozen=True)
class GemmCase:
    name: str
    m: int
    n: int
    k: int
    dtype: torch.dtype
    allow_tf32: bool
    a_transposed_input: bool = False


@dataclasses.dataclass(frozen=True)
class Result:
    name: str
    dtype: str
    m: int
    n: int
    k: int
    allow_tf32: bool
    a_layout: str
    milliseconds: float
    tflops: float
    arithmetic_intensity: float
    bandwidth_tbps: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch GEMM kernels and plot an A100 roofline."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/gemm_roofline"),
        help="Directory for benchmark CSV and roofline plot.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Warmup iterations per GEMM case.",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Timed iterations per GEMM case.",
    )
    parser.add_argument(
        "--min-seconds",
        type=float,
        default=0.5,
        help="Increase timed iterations until at least this many seconds are measured.",
    )
    parser.add_argument(
        "--peak-fp32-tflops",
        type=float,
        default=19.5,
        help="A100 dense FP32 peak used for the roofline.",
    )
    parser.add_argument(
        "--peak-tf32-tflops",
        type=float,
        default=156.0,
        help="A100 dense TF32 tensor core peak used for the roofline.",
    )
    parser.add_argument(
        "--peak-fp16-tflops",
        type=float,
        default=312.0,
        help="A100 dense FP16/BF16 tensor core peak used for the roofline.",
    )
    parser.add_argument(
        "--hbm-tbps",
        type=float,
        default=1.555,
        help="A100 SXM HBM2 bandwidth in TB/s. Use 1.555 for SXM, about 1.2 for PCIe.",
    )
    return parser.parse_args()


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def make_cases(device: torch.device) -> list[GemmCase]:
    shapes = [
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (8192, 8192, 8192),
        (8192, 8192, 1024),
        (16384, 4096, 1024),
        (4096, 16384, 1024),
    ]

    cases: list[GemmCase] = []
    for m, n, k in shapes:
        cases.append(GemmCase("fp32_simt", m, n, k, torch.float32, False))
        cases.append(GemmCase("fp32_tf32", m, n, k, torch.float32, True))
        cases.append(GemmCase("fp16_tensorcore", m, n, k, torch.float16, False))

        if torch.cuda.is_bf16_supported():
            cases.append(GemmCase("bf16_tensorcore", m, n, k, torch.bfloat16, False))

    # A layout-sensitive case that still computes [m, k] @ [k, n].
    for m, n, k in [(4096, 4096, 4096), (8192, 8192, 1024)]:
        cases.append(
            GemmCase(
                "fp16_a_noncontiguous",
                m,
                n,
                k,
                torch.float16,
                False,
                a_transposed_input=True,
            )
        )

    return cases


def make_inputs(case: GemmCase, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if case.a_transposed_input:
        # Produce a non-contiguous [m, k] view with stride (1, m).
        base = torch.randn((case.k, case.m), device=device, dtype=case.dtype)
        a = base.t()
    else:
        a = torch.randn((case.m, case.k), device=device, dtype=case.dtype)

    b = torch.randn((case.k, case.n), device=device, dtype=case.dtype)
    return a, b


def gemm_flops(m: int, n: int, k: int) -> int:
    return 2 * m * n * k


def gemm_bytes(m: int, n: int, k: int, dtype: torch.dtype) -> int:
    element_bytes = BYTES_PER_ELEMENT[dtype]
    return (m * k + k * n + m * n) * element_bytes


def arithmetic_intensity(case: GemmCase) -> float:
    return gemm_flops(case.m, case.n, case.k) / gemm_bytes(
        case.m, case.n, case.k, case.dtype
    )


def benchmark_case(
    case: GemmCase,
    device: torch.device,
    warmup: int,
    iters: int,
    min_seconds: float,
) -> Result:
    torch.backends.cuda.matmul.allow_tf32 = case.allow_tf32
    torch.backends.cudnn.allow_tf32 = case.allow_tf32

    a, b = make_inputs(case, device)
    c = torch.empty((case.m, case.n), device=device, dtype=case.dtype)

    for _ in range(warmup):
        torch.mm(a, b, out=c)
    torch.cuda.synchronize()

    timings_ms: list[float] = []
    timed_iters = max(1, iters)

    while True:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for _ in range(timed_iters):
            torch.mm(a, b, out=c)
        end.record()
        torch.cuda.synchronize()

        elapsed_ms = start.elapsed_time(end)
        timings_ms.append(elapsed_ms / timed_iters)

        if elapsed_ms / 1000.0 >= min_seconds or timed_iters >= iters * 16:
            break
        timed_iters *= 2

    median_ms = statistics.median(timings_ms)
    seconds = median_ms / 1000.0
    flops = gemm_flops(case.m, case.n, case.k)
    bytes_moved = gemm_bytes(case.m, case.n, case.k, case.dtype)

    return Result(
        name=case.name,
        dtype=dtype_name(case.dtype),
        m=case.m,
        n=case.n,
        k=case.k,
        allow_tf32=case.allow_tf32,
        a_layout="noncontiguous" if case.a_transposed_input else "contiguous",
        milliseconds=median_ms,
        tflops=flops / seconds / 1e12,
        arithmetic_intensity=arithmetic_intensity(case),
        bandwidth_tbps=bytes_moved / seconds / 1e12,
    )


def write_csv(path: Path, results: Iterable[Result]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [dataclasses.asdict(result) for result in results]
    if not rows:
        raise ValueError("No benchmark results to write.")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def roofline_y(intensity: list[float], bandwidth_tbps: float, peak_tflops: float) -> list[float]:
    return [min(peak_tflops, x * bandwidth_tbps) for x in intensity]


def plot_roofline(
    path: Path,
    results: list[Result],
    hbm_tbps: float,
    peak_fp32_tflops: float,
    peak_tf32_tflops: float,
    peak_fp16_tflops: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    min_ai = min(result.arithmetic_intensity for result in results)
    max_ai = max(result.arithmetic_intensity for result in results)
    xs = [
        10 ** x
        for x in [
            math.log10(min_ai / 2) + i * (math.log10(max_ai * 2) - math.log10(min_ai / 2)) / 200
            for i in range(201)
        ]
    ]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(xs, roofline_y(xs, hbm_tbps, peak_fp32_tflops), label="A100 FP32 peak", lw=2)
    ax.plot(xs, roofline_y(xs, hbm_tbps, peak_tf32_tflops), label="A100 TF32 peak", lw=2)
    ax.plot(xs, roofline_y(xs, hbm_tbps, peak_fp16_tflops), label="A100 FP16/BF16 peak", lw=2)

    markers = {
        "fp32_simt": "o",
        "fp32_tf32": "s",
        "fp16_tensorcore": "^",
        "bf16_tensorcore": "D",
        "fp16_a_noncontiguous": "X",
    }
    for result in results:
        ax.scatter(
            result.arithmetic_intensity,
            result.tflops,
            marker=markers.get(result.name, "o"),
            s=70,
            alpha=0.85,
            label=result.name,
        )
        ax.annotate(
            f"{result.m}x{result.n}x{result.k}",
            (result.arithmetic_intensity, result.tflops),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            alpha=0.8,
        )

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=False))
    ax.legend(unique.values(), unique.keys(), loc="lower right", fontsize=8)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Sustained performance (TFLOP/s)")
    ax.set_title("PyTorch GEMM on A100 Roofline")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.set_ylim(bottom=max(0.01, min(result.tflops for result in results) / 2))

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def print_summary(results: list[Result]) -> None:
    header = (
        f"{'kernel':<22} {'shape':<20} {'dtype':<8} {'layout':<14} "
        f"{'ms':>9} {'TFLOP/s':>10} {'AI':>10}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        shape = f"{result.m}x{result.n}x{result.k}"
        print(
            f"{result.name:<22} {shape:<20} {result.dtype:<8} {result.a_layout:<14} "
            f"{result.milliseconds:9.3f} {result.tflops:10.2f} "
            f"{result.arithmetic_intensity:10.1f}"
        )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark.")

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    torch.cuda.empty_cache()

    gpu_name = torch.cuda.get_device_name(device)
    print(f"Running on: {gpu_name}")
    if "A100" not in gpu_name.upper():
        print("Warning: this is not an A100, but the plot uses A100 roofline limits.")

    results: list[Result] = []
    for case in make_cases(device):
        print(
            f"Benchmarking {case.name} {case.m}x{case.n}x{case.k} "
            f"{dtype_name(case.dtype)}..."
        )
        results.append(
            benchmark_case(
                case=case,
                device=device,
                warmup=args.warmup,
                iters=args.iters,
                min_seconds=args.min_seconds,
            )
        )

    csv_path = args.out_dir / "gemm_results.csv"
    plot_path = args.out_dir / "a100_gemm_roofline.png"
    write_csv(csv_path, results)
    plot_roofline(
        plot_path,
        results,
        hbm_tbps=args.hbm_tbps,
        peak_fp32_tflops=args.peak_fp32_tflops,
        peak_tf32_tflops=args.peak_tf32_tflops,
        peak_fp16_tflops=args.peak_fp16_tflops,
    )

    print_summary(results)
    print(f"\nWrote: {csv_path}")
    print(f"Wrote: {plot_path}")


if __name__ == "__main__":
    main()
