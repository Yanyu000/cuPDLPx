# GB10 Profiling And Benchmarking

This is the Phase 1 harness for cuPDLPx performance work on NVIDIA GB10. It launches the existing CLI and NVIDIA profilers; it does not alter solver logic, CUDA kernels, termination criteria, or public APIs.

Generated artifacts are written outside Git under:

```text
~/benchmark-results/lp/<hostname>/cupdlpx/profiling/
```

## Initial Hypothesis

For medium and large LPs, steady-state runtime is expected to be split between cuSPARSE `Ax`/`A^T y` and memory-bound vector work. At each termination evaluation, `compute_residual` performs two extra SpMVs, one full residual kernel, two norms, three dots/sums, and host-visible scalar results. If those evaluation passes occupy a material fraction of block time, fusing residual/objective post-processing is a lower-risk first optimization than replacing SpMV. CUDA Graph launch overhead is expected to matter mainly on small instances.

This is a hypothesis, not a result. Phase 1 must disconfirm it when the timeline shows SpMV, vector updates, fixed-point evaluation, setup, or graph/API overhead dominating instead.

## Pinned Instances

| Size | Instance | Rows | Columns | Nonzeros |
| --- | --- | ---: | ---: | ---: |
| small | `pypsa_medium` | 22,025 | 8,249 | 42,409 |
| medium | `pypsa-eur-elec_50_168h` | 134,766 | 64,877 | 258,209 |
| large | `osa-60` | 10,280 | 232,966 | 1,397,793 |

The harness expects data under `~/benchmark-data/lp`. Override it with `--data-root` when needed.

## Preflight

Use the existing pinned executable for the baseline. Build experiments into a different directory later.

```bash
cd ~/github/cuPDLPx
python3 benchmarks/profiling/profile_gb10.py check
```

The command verifies all three inputs, `nvidia-smi`, `nsys`, `ncu`, and the executable. It prints the exact solver command without starting a solve.

Record an idle GPU before each timing batch:

```bash
nvidia-smi --query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used --format=csv
```

Do not compare a run while another process is using the GPU. Keep persistence, power, and clock policy unchanged across baseline and experiment.

## End-To-End Baseline

Run one warmup and five measured solves for each size with the production tolerances:

```bash
python3 benchmarks/profiling/profile_gb10.py baseline \
  --executable build-baseline/cupdlpx \
  --warmups 1 \
  --repetitions 5 \
  --time-limit 3600 \
  --eval-freq 200
```

`baseline.csv` contains wall time, solver time, iterations, status, objectives, residuals, gap, evaluation-block count, and coarse solver time per block. The per-block column is only a normalization of total solver time; use Nsight for a phase breakdown.

The existing general benchmark runner remains useful for larger regression suites:

```bash
cd ~/github/lp-benchmarks
python3 run_benchmark.py \
  --manifest manifests/netlib-feasible.csv \
  --data-root ~/benchmark-data/lp/netlib/feasible \
  --solver-config solvers/cupdlpx.json \
  --executable ~/github/cuPDLPx/build-baseline/cupdlpx \
  --output-dir ~/benchmark-results/lp/mlo-spark/cupdlpx/$(git -C ~/github/cuPDLPx rev-parse --short HEAD)/$(date -u +%Y%m%d-%H%M%S)-regression \
  --select role=regression \
  --warmups 1 --repetitions 5 --time-limit 3600
```

## Nsight Systems

Capture a fixed 20,000-iteration workload with strict profiling tolerances so the three traces have the same maximum work budget:

```bash
cd ~/github/cuPDLPx
python3 benchmarks/profiling/profile_gb10.py nsys --size small  --iter-limit 20000 --time-limit 3600
python3 benchmarks/profiling/profile_gb10.py nsys --size medium --iter-limit 20000 --time-limit 3600
python3 benchmarks/profiling/profile_gb10.py nsys --size large  --iter-limit 20000 --time-limit 3600
```

For a separate bandwidth/utilization sample, enable GB10 GPU metrics. This can require performance-counter permission:

```bash
python3 benchmarks/profiling/profile_gb10.py nsys \
  --size large --iter-limit 20000 --time-limit 3600 --gpu-metrics
```

The exact underlying command is saved as `command.txt`. Its core is:

```bash
nsys profile \
  --trace=cuda,nvtx,cublas,cusparse,osrt \
  --cuda-graph-trace=node \
  --sample=none --cpuctxsw=none \
  --force-overwrite=true \
  --output <report-base> \
  build-baseline/cupdlpx <fixed-profile-options> <instance> <solver-output>
```

Each run retains the `.nsys-rep`, solver output, logs, metadata, and these CSV exports:

- `cuda_gpu_trace.csv`: ordered graph nodes and kernels for block-level attribution.
- `cuda_gpu_kern_sum.csv`: aggregate SpMV, vector, residual, norm, and reduction kernel time.
- `cuda_api_sum.csv`: CUDA API and synchronization overhead.
- `cuda_gpu_mem_time_sum.csv` and `cuda_gpu_mem_size_sum.csv`: transfer activity, not device HBM throughput.
- `nvtx_sum.csv`: ranges when available.

Open a report interactively when sequence-level attribution is needed:

```bash
nsys-ui ~/benchmark-results/lp/mlo-spark/cupdlpx/profiling/<run>/<instance>.nsys-rep
```

`cupdlpx_spmv_Ax` and `cupdlpx_spmv_ATx` currently call the same backend entry point. Without distinct NVTX ranges, kernel names alone may not reliably label `Ax` versus `A^T y`. Use call order, dimensions, and graph-node context only when they make attribution unambiguous; otherwise report combined SpMV time and carry the gap into Phase 2.

## Nsight Compute

First identify exact demangled kernel names and launch positions in the Systems trace. Then collect a small targeted sample; do not replay the whole solve with a full metric set.

```bash
python3 benchmarks/profiling/profile_gb10.py ncu \
  --size large \
  --iter-limit 20000 \
  --time-limit 3600 \
  --kernel-regex '(compute_residual_kernel|<exact-spmv-or-reduction-name>)' \
  --launch-skip 0 \
  --launch-count 10
```

The harness requests `SpeedOfLight` and `MemoryWorkloadAnalysis`. Use their achieved memory throughput, DRAM/L2 bytes, cache hit rates, occupancy, and issue/utilization data to classify selected kernels. Nsight Compute changes execution through replay, so its elapsed solve time is not a benchmark result.

## Metric Attribution

| Requested metric | Source |
| --- | --- |
| End-to-end solve time | `baseline.csv`: `wall_time_sec`, `solver_time_sec` |
| Time per PDHG evaluation block | Systems graph timeline; total-time normalization is in `baseline.csv` |
| `Ax` and `A^T y` | Systems CUDA/cuSPARSE kernels and graph order; combine when ambiguous |
| Residual computation | `compute_residual_kernel` plus its two SpMVs and following reductions |
| cuBLAS norm/dot | cuBLAS trace and associated reduction kernels |
| CUDA Graph exterior | gap around graph replay, CUDA API summary, fixed-point/residual sequence |
| HBM/bandwidth pressure | Systems GPU metrics and targeted Compute memory analysis |

## Likely Later Edit Sites

No files below are changed in Phase 1.

- `src/utils.cu`: `compute_residual`, `compute_residual_kernel`, `get_vector_sum`, and norm/dot calls.
- `internal/internal_types.h`: optional reduction workspace, validation state, or guarded fallback state.
- `src/solver.cu`: only if minimal ranges or phase selection are later justified; CUDA Graph capture must remain.
- `src/spmv_backend.cu`: Phase 4 experimental backend only, with cuSPARSE retained as default.
- `CMakeLists.txt`: an explicit experimental compile-time switch if a runtime switch is unsuitable.
- `test/test_numerical.py` and neighboring solver tests: same-iterate and end-to-end numerical checks.

## Gate For The Next Phase

Proceed to bottleneck analysis only when all of these are true:

1. Small, medium, and large baseline runs have one warmup and at least five measured repetitions with identical arguments.
2. All compared runs exit successfully and preserve valid status, objectives, residuals, gap, and iteration data.
3. Median and spread are reported; timing coefficient of variation is at most 5%, or instability is explained and the batch is rerun.
4. Systems traces cover the steady-state graph plus residual/fixed-point evaluation for all sizes.
5. At least 90% of relevant GPU time is attributed to SpMV, vector updates, residual/fixed-point work, reductions, graph/API overhead, or an explicit `unknown` bucket.
6. The proposed Phase 3 target is measured, not assumed. Residual/reduction fusion is a go only if that path is material on a medium or large case, such as at least 10% of GPU time or 20% of termination-evaluation overhead, and evidence indicates launch or memory-traffic pressure.

If the gate fails, improve measurement or choose the measured dominant path. Do not implement fused SpMV during the residual/reduction phase.