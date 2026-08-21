#!/usr/bin/env python3
"""Collect reproducible cuPDLPx benchmark and Nsight artifacts on GB10."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXECUTABLE = REPO_ROOT / "build-baseline" / "cupdlpx"
DEFAULT_DATA_ROOT = Path.home() / "benchmark-data" / "lp"
DEFAULT_RESULTS_ROOT = (
    Path.home() / "benchmark-results" / "lp" / platform.node() / "cupdlpx" / "profiling"
)


@dataclass(frozen=True)
class Instance:
    size: str
    name: str
    relative_path: str
    rows: int
    columns: int
    nonzeros: int


INSTANCES = {
    instance.size: instance
    for instance in (
        Instance("small", "pypsa_medium", "energy/pypsa_medium.mps", 22025, 8249, 42409),
        Instance(
            "medium",
            "pypsa-eur-elec_50_168h",
            "energy/pypsa-eur-elec_50_168h.mps",
            134766,
            64877,
            258209,
        ),
        Instance("large", "osa-60", "netlib/feasible/osa-60.mps", 10280, 232966, 1397793),
    )
}


SUMMARY_FIELDS = {
    "Termination Reason": "status",
    "Presolve Time (sec)": "presolve_time_sec",
    "Precondition time (sec)": "precondition_time_sec",
    "Runtime (sec)": "solver_time_sec",
    "Iterations Count": "iterations",
    "Primal Objective Value": "primal_objective",
    "Dual Objective Value": "dual_objective",
    "Relative Primal Residual": "relative_primal_residual",
    "Relative Dual Residual": "relative_dual_residual",
    "Relative Objective Gap": "relative_objective_gap",
}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def run_capture(command: Sequence[str], cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return (result.stdout or result.stderr).strip()


def file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_metadata() -> dict[str, Any]:
    return {
        "commit": run_capture(["git", "rev-parse", "HEAD"], REPO_ROOT),
        "commit_short": run_capture(["git", "rev-parse", "--short", "HEAD"], REPO_ROOT),
        "branch": run_capture(["git", "branch", "--show-current"], REPO_ROOT),
        "dirty": bool(run_capture(["git", "status", "--short"], REPO_ROOT)),
    }


def machine_metadata(executable: Path, data_root: Path) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu": run_capture(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        ),
        "nvcc": run_capture(["nvcc", "--version"]),
        "nsys": run_capture(["nsys", "--version"]),
        "ncu": run_capture(["ncu", "--version"]),
        "executable": str(executable),
        "executable_sha256": file_sha256(executable),
        "data_root": str(data_root),
        "git": git_metadata(),
        "instances": [asdict(instance) for instance in INSTANCES.values()],
    }


def resolve_instance(data_root: Path, size: str) -> tuple[Instance, Path]:
    instance = INSTANCES[size]
    instance_path = (data_root / instance.relative_path).resolve()
    if not instance_path.is_file():
        raise FileNotFoundError(f"missing {size} instance: {instance_path}")
    return instance, instance_path


def solver_command(
    executable: Path,
    instance_path: Path,
    output_dir: Path,
    time_limit: float,
    eval_freq: int,
    iter_limit: int | None = None,
    strict_profile_tolerance: bool = False,
) -> list[str]:
    command = [
        str(executable),
        "--quiet",
        "--time_limit",
        str(time_limit),
        "--eps_opt",
        "1e-12" if strict_profile_tolerance else "1e-4",
        "--eps_feas",
        "1e-12" if strict_profile_tolerance else "1e-4",
        "--eval_freq",
        str(eval_freq),
    ]
    if iter_limit is not None:
        command.extend(["--iter_limit", str(iter_limit)])
    command.extend([str(instance_path), str(output_dir)])
    return command


def parse_summary(output_dir: Path) -> dict[str, Any]:
    matches = list(output_dir.glob("*_summary.txt"))
    if len(matches) != 1:
        return {"parse_error": f"expected one summary, found {len(matches)}"}

    parsed: dict[str, Any] = {}
    with matches[0].open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            key, separator, value = line.partition(":")
            output_key = SUMMARY_FIELDS.get(key.strip())
            if not separator or output_key is None:
                continue
            parsed[output_key] = value.strip()

    for key in ("iterations",):
        if key in parsed:
            parsed[key] = int(parsed[key])
    for key in set(SUMMARY_FIELDS.values()) - {"status", "iterations"}:
        if key in parsed:
            parsed[key] = float(parsed[key])
    return parsed


def write_csv(file_path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with file_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_run_dir(results_root: Path, label: str) -> Path:
    commit = git_metadata()["commit_short"] or "unknown"
    run_dir = results_root / f"{utc_timestamp()}-{commit}-{label}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_metadata(run_dir: Path, executable: Path, data_root: Path, args: argparse.Namespace) -> None:
    arguments = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "handler"
    }
    metadata = {
        **machine_metadata(executable, data_root),
        "arguments": arguments,
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def execute_logged(command: list[str], output_dir: Path) -> tuple[int, float]:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    started = time.perf_counter()
    process = subprocess.run(command, cwd=REPO_ROOT, check=False, capture_output=True, text=True)
    wall_time = time.perf_counter() - started
    (output_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
    (output_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
    return process.returncode, wall_time


def command_check(args: argparse.Namespace) -> int:
    errors: list[str] = []
    if not args.executable.is_file():
        errors.append(f"missing executable: {args.executable}")
    for size in INSTANCES:
        try:
            instance, instance_path = resolve_instance(args.data_root, size)
            print(
                f"{size:6} {instance.name:30} rows={instance.rows:<9} "
                f"cols={instance.columns:<9} nnz={instance.nonzeros:<9} {instance_path}"
            )
        except FileNotFoundError as error:
            errors.append(str(error))
    for tool in ("nvidia-smi", "nsys", "ncu"):
        tool_path = shutil.which(tool)
        if tool_path:
            print(f"{tool:10} {tool_path}")
        else:
            errors.append(f"missing tool: {tool}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    _, instance_path = resolve_instance(args.data_root, "medium")
    preview = solver_command(
        args.executable,
        instance_path,
        Path("<output-dir>"),
        args.time_limit,
        args.eval_freq,
        args.iter_limit,
        strict_profile_tolerance=True,
    )
    print(f"profile solver command:\n  {shlex.join(preview)}")
    return 0


def command_baseline(args: argparse.Namespace) -> int:
    run_dir = create_run_dir(args.results_root, "baseline")
    write_metadata(run_dir, args.executable, args.data_root, args)
    rows: list[dict[str, Any]] = []

    for size in args.sizes:
        instance, instance_path = resolve_instance(args.data_root, size)
        total_runs = args.warmups + args.repetitions
        for run_index in range(total_runs):
            is_warmup = run_index < args.warmups
            measured_index = run_index - args.warmups
            run_kind = "warmup" if is_warmup else "measured"
            display_index = run_index if is_warmup else measured_index
            output_dir = run_dir / "runs" / instance.name / f"{run_kind}-{display_index:02d}"
            command = solver_command(
                args.executable,
                instance_path,
                output_dir,
                args.time_limit,
                args.eval_freq,
            )
            print(f"{size} {run_kind} {display_index}: {instance.name}", flush=True)
            return_code, wall_time = execute_logged(command, output_dir)
            if is_warmup:
                continue
            summary = parse_summary(output_dir)
            iterations = int(summary.get("iterations", 0))
            blocks = iterations / args.eval_freq if iterations else 0.0
            row = {
                "size": size,
                "instance": instance.name,
                "run_index": measured_index,
                "return_code": return_code,
                "wall_time_sec": wall_time,
                "evaluation_blocks": blocks,
                **summary,
            }
            solver_time = float(summary.get("solver_time_sec", 0.0))
            row["solver_time_per_evaluation_block_ms"] = 1000.0 * solver_time / blocks if blocks else ""
            rows.append(row)
            write_csv(run_dir / "baseline.csv", rows)

    print(f"wrote {len(rows)} measured runs to {run_dir}")
    return 0 if all(row["return_code"] == 0 for row in rows) else 1


def export_nsys_stats(nsys_rep: Path, output_dir: Path) -> None:
    reports = (
        "cuda_api_sum",
        "cuda_gpu_kern_sum",
        "cuda_gpu_mem_time_sum",
        "cuda_gpu_mem_size_sum",
        "cuda_gpu_trace",
        "nvtx_sum",
    )
    for report in reports:
        process = subprocess.run(
            ["nsys", "stats", "--report", report, "--format", "csv", "--output", "-", str(nsys_rep)],
            check=False,
            capture_output=True,
            text=True,
        )
        (output_dir / f"{report}.csv").write_text(process.stdout, encoding="utf-8")
        if process.stderr:
            (output_dir / f"{report}.stderr.log").write_text(process.stderr, encoding="utf-8")


def command_nsys(args: argparse.Namespace) -> int:
    instance, instance_path = resolve_instance(args.data_root, args.size)
    run_dir = create_run_dir(args.results_root, f"nsys-{args.size}")
    solver_output = run_dir / "solver-output"
    solver_output.mkdir()
    write_metadata(run_dir, args.executable, args.data_root, args)

    solver = solver_command(
        args.executable,
        instance_path,
        solver_output,
        args.time_limit,
        args.eval_freq,
        args.iter_limit,
        strict_profile_tolerance=True,
    )
    report_base = run_dir / instance.name
    command = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx,cublas,cusparse,osrt",
        "--cuda-graph-trace=node",
        "--sample=none",
        "--cpuctxsw=none",
        "--force-overwrite=true",
        "--output",
        str(report_base),
    ]
    if args.gpu_metrics:
        command.extend(["--gpu-metrics-devices=all", "--gpu-metrics-frequency=10000"])
    command.extend(solver)
    (run_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    print(shlex.join(command), flush=True)
    process = subprocess.run(command, cwd=REPO_ROOT, check=False, capture_output=True, text=True)
    (run_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
    (run_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
    if process.returncode != 0:
        print(f"nsys failed; see {run_dir / 'stderr.log'}", file=sys.stderr)
        return process.returncode

    nsys_rep = report_base.with_suffix(".nsys-rep")
    if not nsys_rep.is_file():
        print(f"nsys report not found: {nsys_rep}", file=sys.stderr)
        return 1
    export_nsys_stats(nsys_rep, run_dir)
    print(f"wrote Nsight Systems artifacts to {run_dir}")
    return 0


def command_ncu(args: argparse.Namespace) -> int:
    instance, instance_path = resolve_instance(args.data_root, args.size)
    run_dir = create_run_dir(args.results_root, f"ncu-{args.size}")
    solver_output = run_dir / "solver-output"
    solver_output.mkdir()
    write_metadata(run_dir, args.executable, args.data_root, args)

    solver = solver_command(
        args.executable,
        instance_path,
        solver_output,
        args.time_limit,
        args.eval_freq,
        args.iter_limit,
        strict_profile_tolerance=True,
    )
    report_base = run_dir / instance.name
    command = [
        "ncu",
        "--target-processes",
        "all",
        "--replay-mode",
        "kernel",
        "--section",
        "SpeedOfLight",
        "--section",
        "MemoryWorkloadAnalysis",
        "--kernel-name",
        f"regex:{args.kernel_regex}",
        "--launch-skip",
        str(args.launch_skip),
        "--launch-count",
        str(args.launch_count),
        "--force-overwrite",
        "--export",
        str(report_base),
    ]
    command.extend(solver)
    (run_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    print(shlex.join(command), flush=True)
    process = subprocess.run(command, cwd=REPO_ROOT, check=False, capture_output=True, text=True)
    (run_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
    (run_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
    if process.returncode != 0:
        print(f"ncu failed; see {run_dir / 'stderr.log'}", file=sys.stderr)
        return process.returncode
    print(f"wrote Nsight Compute artifacts to {run_dir}")
    return 0


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--executable", type=Path, default=DEFAULT_EXECUTABLE)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--time-limit", type=float, default=3600.0)
    parser.add_argument("--eval-freq", type=int, default=200)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="validate tools/data and print a profiling command")
    add_common_arguments(check_parser)
    check_parser.add_argument("--iter-limit", type=int, default=20000)
    check_parser.set_defaults(handler=command_check)

    baseline_parser = subparsers.add_parser("baseline", help="collect repeated end-to-end solve timings")
    add_common_arguments(baseline_parser)
    baseline_parser.add_argument("--sizes", nargs="+", choices=INSTANCES, default=list(INSTANCES))
    baseline_parser.add_argument("--warmups", type=int, default=1)
    baseline_parser.add_argument("--repetitions", type=int, default=5)
    baseline_parser.set_defaults(handler=command_baseline)

    nsys_parser = subparsers.add_parser("nsys", help="capture a CUDA Graph and library timeline")
    add_common_arguments(nsys_parser)
    nsys_parser.add_argument("--size", choices=INSTANCES, default="medium")
    nsys_parser.add_argument("--iter-limit", type=int, default=20000)
    nsys_parser.add_argument("--gpu-metrics", action="store_true")
    nsys_parser.set_defaults(handler=command_nsys)

    ncu_parser = subparsers.add_parser("ncu", help="collect bandwidth metrics for kernels selected from nsys")
    add_common_arguments(ncu_parser)
    ncu_parser.add_argument("--size", choices=INSTANCES, default="large")
    ncu_parser.add_argument("--iter-limit", type=int, default=20000)
    ncu_parser.add_argument(
        "--kernel-regex",
        default="(compute_residual_kernel|.*spmv.*|.*dot.*|.*nrm2.*)",
    )
    ncu_parser.add_argument("--launch-skip", type=int, default=0)
    ncu_parser.add_argument("--launch-count", type=int, default=10)
    ncu_parser.set_defaults(handler=command_ncu)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.executable = args.executable.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    args.results_root = args.results_root.expanduser().resolve()
    if args.eval_freq < 3:
        parser.error("--eval-freq must be at least 3")
    if getattr(args, "warmups", 0) < 0 or getattr(args, "repetitions", 1) < 1:
        parser.error("warmups must be nonnegative and repetitions must be positive")
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())