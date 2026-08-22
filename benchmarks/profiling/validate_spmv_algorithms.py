#!/usr/bin/env python3
"""Compare default ALG2 and experimental ALG1 across Phase 5 cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path.home() / "benchmark-data" / "lp"
DEFAULT_RESULTS_ROOT = (
    Path.home() / "benchmark-results" / "lp" / platform.node() / "cupdlpx" / "profiling"
)
POWER_STATS_PATTERN = re.compile(
    r"cupdlpx_power_iteration: iterations=(?P<iterations>\d+) "
    r"estimate=(?P<estimate>\S+) initial_step_size=(?P<initial_step_size>\S+)"
)
SUMMARY_FIELDS = {
    "Termination Reason": "status",
    "Iterations Count": "iterations",
    "Primal Objective Value": "primal_objective",
    "Dual Objective Value": "dual_objective",
    "Relative Primal Residual": "relative_primal_residual",
    "Relative Dual Residual": "relative_dual_residual",
    "Absolute Objective Gap": "absolute_objective_gap",
    "Relative Objective Gap": "relative_objective_gap",
}
NUMERICAL_FIELDS = tuple(set(SUMMARY_FIELDS.values()) - {"status", "iterations"})


@dataclass(frozen=True)
class ValidationCase:
    name: str
    category: str
    relative_path: str
    expected_status: str | None = None
    feasibility_polishing: bool = False


CASES = (
    ValidationCase("osa-60", "netlib-wide", "netlib/feasible/osa-60.mps"),
    ValidationCase("agg", "netlib-tall-sparse", "netlib/feasible/agg.mps"),
    ValidationCase("pypsa_medium", "energy-tall-sparse", "energy/pypsa_medium.mps"),
    ValidationCase(
        "times-etimeseu-france",
        "energy-balanced-sparse",
        "energy/times-etimeseu-france-elec+heat-co2-single_stage-1-64ts.mps",
    ),
    ValidationCase(
        "infeasible",
        "synthetic-infeasible",
        "fixtures/infeasible.mps",
        expected_status="ITERATION_LIMIT",
        feasibility_polishing=True,
    ),
    ValidationCase(
        "unbounded",
        "synthetic-unbounded",
        "fixtures/unbounded.mps",
        expected_status="ITERATION_LIMIT",
        feasibility_polishing=True,
    ),
)

INFEASIBLE_MPS = """NAME          INFEASIBLE
ROWS
 N  OBJ
 G  LOWER
 L  UPPER
COLUMNS
    X         OBJ       1
    X         LOWER     1
    X         UPPER     1
RHS
    RHS1      LOWER     1
    RHS1      UPPER     0
BOUNDS
 LO BND1      X         0
ENDATA
"""

UNBOUNDED_MPS = """NAME          UNBOUNDED
ROWS
 N  OBJ
 E  LINK
COLUMNS
    X         OBJ      -1
    X         LINK      1
    Y         LINK     -1
RHS
    RHS1      LINK      0
BOUNDS
 LO BND1      X         0
 LO BND1      Y         0
ENDATA
"""


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def run_capture(command: list[str]) -> str:
    try:
        result = subprocess.run(command, cwd=REPO_ROOT, check=False, capture_output=True, text=True, timeout=15)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return (result.stdout or result.stderr).strip()


def file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_summary(output_dir: Path) -> dict[str, Any]:
    summaries = list(output_dir.glob("*_summary.txt"))
    if len(summaries) != 1:
        raise ValueError(f"expected one solver summary in {output_dir}, found {len(summaries)}")

    parsed: dict[str, Any] = {}
    for line in summaries[0].read_text(encoding="utf-8", errors="replace").splitlines():
        key, separator, value = line.partition(":")
        output_key = SUMMARY_FIELDS.get(key.strip())
        if separator and output_key:
            parsed[output_key] = value.strip()

    if "iterations" in parsed:
        parsed["iterations"] = int(parsed["iterations"])
    for key in NUMERICAL_FIELDS:
        if key in parsed:
            parsed[key] = float(parsed[key])
    return parsed


def parse_power_stats(stderr: str) -> dict[str, Any]:
    matches = list(POWER_STATS_PATTERN.finditer(stderr))
    if len(matches) != 1:
        raise ValueError(f"expected one power-iteration stats line, found {len(matches)}")
    values = matches[0].groupdict()
    return {
        "iterations": int(values["iterations"]),
        "estimate": float(values["estimate"]),
        "initial_step_size": float(values["initial_step_size"]),
    }


def write_fixtures(fixtures_dir: Path) -> None:
    fixtures_dir.mkdir(parents=True)
    (fixtures_dir / "infeasible.mps").write_text(INFEASIBLE_MPS, encoding="ascii")
    (fixtures_dir / "unbounded.mps").write_text(UNBOUNDED_MPS, encoding="ascii")


def resolve_case_path(case: ValidationCase, data_root: Path, run_dir: Path) -> Path:
    base = run_dir if case.relative_path.startswith("fixtures/") else data_root
    case_path = base / case.relative_path
    if not case_path.is_file():
        raise FileNotFoundError(f"missing {case.name}: {case_path}")
    return case_path


def solve(
    executable: Path,
    variant: str,
    case: ValidationCase,
    case_path: Path,
    run_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    output_dir = run_dir / "runs" / variant / case.name
    output_dir.mkdir(parents=True)
    command = [
        str(executable),
        "--quiet",
        "--no_presolve",
        "--time_limit",
        str(args.time_limit),
        "--iter_limit",
        str(args.iter_limit),
        "--eps_opt",
        str(args.eps),
        "--eps_feas",
        str(args.eps),
        "--eval_freq",
        str(args.eval_freq),
    ]
    if case.feasibility_polishing:
        command.append("--feasibility_polishing")
    command.extend([str(case_path), str(output_dir)])

    environment = os.environ.copy()
    environment["CUPDLPX_POWER_ITERATION_STATS"] = "1"
    (output_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    process = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=args.time_limit + 60,
    )
    (output_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
    (output_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")

    result: dict[str, Any] = {"return_code": process.returncode}
    if process.returncode == 0:
        result["summary"] = parse_summary(output_dir)
        result["power_iteration"] = parse_power_stats(process.stderr)
    return result


def compare_case(
    case: ValidationCase,
    default: dict[str, Any],
    alg1: dict[str, Any],
    numerical_rtol: float,
    numerical_atol: float,
) -> list[str]:
    failures: list[str] = []
    for variant, result in (("default", default), ("alg1", alg1)):
        if result["return_code"] != 0:
            failures.append(f"{variant} exited {result['return_code']}")
            continue
        power = result["power_iteration"]
        if power["iterations"] < 1:
            failures.append(f"{variant} reported no power iterations")
        expected_step = 0.998 / power["estimate"]
        if not math.isclose(power["initial_step_size"], expected_step, rel_tol=1e-15, abs_tol=0.0):
            failures.append(f"{variant} initial step does not equal 0.998 / estimate")
        if case.expected_status and result["summary"].get("status") != case.expected_status:
            failures.append(
                f"{variant} status {result['summary'].get('status')} != {case.expected_status}"
            )

    if failures:
        return failures

    default_summary = default["summary"]
    alg1_summary = alg1["summary"]
    for key in ("status", "iterations"):
        if default_summary.get(key) != alg1_summary.get(key):
            failures.append(f"{key}: {default_summary.get(key)} != {alg1_summary.get(key)}")
    for key in NUMERICAL_FIELDS:
        default_value = default_summary.get(key)
        alg1_value = alg1_summary.get(key)
        if default_value is None or alg1_value is None:
            failures.append(f"missing {key}")
        elif not math.isclose(
            default_value,
            alg1_value,
            rel_tol=numerical_rtol,
            abs_tol=numerical_atol,
        ):
            failures.append(f"{key}: {default_value:.17g} != {alg1_value:.17g}")

    default_power = default["power_iteration"]
    alg1_power = alg1["power_iteration"]
    for key in ("iterations", "estimate", "initial_step_size"):
        if default_power[key] != alg1_power[key]:
            failures.append(f"power {key}: {default_power[key]!r} != {alg1_power[key]!r}")
    return failures


def metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "git_commit": run_capture(["git", "rev-parse", "HEAD"]),
        "git_branch": run_capture(["git", "branch", "--show-current"]),
        "git_dirty": bool(run_capture(["git", "status", "--short"])),
        "nvcc": run_capture(["nvcc", "--version"]),
        "default_executable": str(args.default_executable),
        "default_executable_sha256": file_sha256(args.default_executable),
        "alg1_executable": str(args.alg1_executable),
        "alg1_executable_sha256": file_sha256(args.alg1_executable),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--default-executable", type=Path, default=REPO_ROOT / "build-spmv-default" / "cupdlpx")
    parser.add_argument("--alg1-executable", type=Path, default=REPO_ROOT / "build-spmv-alg1" / "cupdlpx")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--iter-limit", type=int, default=20000)
    parser.add_argument("--eval-freq", type=int, default=200)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--numerical-rtol", type=float, default=1e-5)
    parser.add_argument("--numerical-atol", type=float, default=1e-10)
    parser.add_argument("--cases", nargs="+", choices=[case.name for case in CASES])
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for attribute in ("default_executable", "alg1_executable", "data_root", "results_root"):
        setattr(args, attribute, getattr(args, attribute).expanduser().resolve())
    for executable in (args.default_executable, args.alg1_executable):
        if not executable.is_file():
            raise FileNotFoundError(executable)
    if (
        args.time_limit <= 0
        or args.iter_limit < 1
        or args.eval_freq < 3
        or args.eps <= 0
        or args.numerical_rtol < 0
        or args.numerical_atol < 0
    ):
        raise ValueError("time limit, iteration limit, evaluation frequency, and tolerances must be positive")

    commit = run_capture(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
    run_dir = args.results_root / f"{utc_timestamp()}-{commit}-phase5-spmv-validation"
    run_dir.mkdir(parents=True)
    write_fixtures(run_dir / "fixtures")
    selected_names = set(args.cases) if args.cases else {case.name for case in CASES}
    selected_cases = [case for case in CASES if case.name in selected_names]

    report: dict[str, Any] = {"metadata": metadata(args), "cases": []}
    any_failures = False
    for case in selected_cases:
        case_path = resolve_case_path(case, args.data_root, run_dir)
        print(f"{case.name}: default ALG2", flush=True)
        default = solve(args.default_executable, "default-alg2", case, case_path, run_dir, args)
        print(f"{case.name}: experimental ALG1", flush=True)
        alg1 = solve(args.alg1_executable, "experimental-alg1", case, case_path, run_dir, args)
        failures = compare_case(case, default, alg1, args.numerical_rtol, args.numerical_atol)
        any_failures |= bool(failures)
        report["cases"].append(
            {
                **asdict(case),
                "path": str(case_path),
                "default": default,
                "alg1": alg1,
                "failures": failures,
            }
        )
        verdict = "PASS" if not failures else "FAIL: " + "; ".join(failures)
        print(f"  {verdict}", flush=True)
        (run_dir / "validation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    print(f"wrote Phase 5 validation artifacts to {run_dir}")
    return 1 if any_failures else 0


if __name__ == "__main__":
    sys.exit(main())