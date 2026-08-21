---
name: cuda-performance
description: 'Profile and optimize cuPDLPx CUDA performance on NVIDIA GB10. Use when collecting Nsight Systems or Nsight Compute traces, analyzing CUDA Graph, cuSPARSE SpMV, residual, norm, dot, reduction, launch, or HBM bottlenecks, implementing guarded GPU optimizations, or validating performance and numerical equivalence.'
argument-hint: 'Phase 1-5, result directory, and optional instance sizes'
user-invocable: true
---

# cuPDLPx CUDA Performance

Run exactly one phase per invocation and stop after its deliverables. Never silently combine implementation phases. If no phase is supplied, start at Phase 1.

Read [the GB10 profiling guide](../../../benchmarks/profiling/README.md) before running commands. Follow [project instructions](../../copilot-instructions.md) throughout.

## Phase 1: Profiling Only

1. Run `python3 benchmarks/profiling/profile_gb10.py check`.
2. Pin the baseline executable, solver parameters, dataset paths, commit, GPU state, and tool versions.
3. Collect repeated end-to-end runs for the small, medium, and large instances.
4. Collect Nsight Systems timelines for all three sizes. Use fixed iteration/evaluation budgets for timeline comparisons.
5. Use Nsight Compute only for a small number of kernels identified from Nsight Systems.
6. Report the short bottleneck hypothesis, exact commands, likely later edit sites, measurement gaps, and Phase 2 acceptance criteria.

Allowed repository edits in this phase are limited to `.github/`, `benchmarks/profiling/`, and profiling documentation. Do not edit `src/`, `internal/`, `include/`, solver tests, CMake behavior, or solver parameters/defaults.

## Phase 2: Analyze Bottlenecks

1. Read raw `.nsys-rep`/`.ncu-rep`, exported CSV files, solver summaries, and baseline distributions.
2. Attribute time to CUDA Graph replay, `Ax`, `A^T y`, vector-update kernels, fixed-point/residual evaluation, cuBLAS norm/dot reductions, synchronization, and setup.
3. Separate startup/presolve costs from steady-state PDHG costs and normalize steady-state work per evaluation block and iteration.
4. Classify the dominant path as bandwidth-, launch-, latency-, or compute-limited using measured evidence.
5. Recommend one smallest optimization. Do not change solver code in this phase.

If `Ax` and `A^T y` cannot be distinguished without ranges, report that limitation. Propose minimal profiling-only NVTX instrumentation as a separate change rather than guessing.

## Phase 3: Low-Risk Optimization

The preferred first target is residual/objective post-processing in `compute_residual`, but only when Phase 2 supports it.

1. Keep cuSPARSE SpMV calls unchanged.
2. Preserve formulas, output fields, and termination criteria.
3. Reduce full-vector passes and launches by fusing compatible post-processing and reductions.
4. Keep a compile-time or runtime fallback when the new reduction path changes risk or ordering.
5. Add same-iterate checks comparing old and new residual/objective quantities.
6. Run numerical tests and the pinned GB10 benchmark protocol before reporting a speedup.

## Phase 4: Experimental Backend

1. Attempt fused `SpMV + update` only if the earlier phases leave SpMV dominant.
2. Keep the existing cuSPARSE backend available and selected by default.
3. Put the experimental backend behind an explicit switch and document unsupported matrix shapes or formats.
4. Validate each backend on identical iterates and across small, medium, large, wide, tall, and irregular matrices.
5. Fall back to cuSPARSE on unsupported inputs or failed checks.

## Phase 5: Validation And Cleanup

1. Run C/C++ and Python correctness suites plus targeted numerical equivalence checks.
2. Re-run warmups and at least five measured repetitions on the pinned GB10 protocol.
3. Report median, spread, speedup, iteration counts, and all acceptance failures; never report only the best run.
4. Verify the default remains cuSPARSE, CUDA Graph capture remains enabled, and the rollback switch works.
5. Update performance tables and user/developer documentation, then prepare a small PR summary with risks and rollback instructions.

## Evidence Rules

- A performance claim must name the executable hash, commit, instance, solver arguments, profiler version, and raw artifact directory.
- Compare only accepted runs with identical parameters and iteration/evaluation budgets.
- Do not infer HBM pressure solely from kernel duration. Use Nsight Compute memory metrics or label the conclusion as a hypothesis.
- Do not claim separate `Ax` and `A^T y` timings when symbol/range evidence cannot distinguish them.