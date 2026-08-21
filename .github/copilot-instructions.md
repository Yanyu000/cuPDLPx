# cuPDLPx Project Guidelines

## Correctness

- Preserve restarted Halpern PDHG mathematics, feasibility and optimality criteria, termination behavior, and public C/Python APIs.
- Treat numerical validation as part of every performance change. Compare status, objectives, residuals, gap, and iterations against the pinned baseline.
- Keep CUDA Graph capture in the main PDHG loop.

## GPU Performance

- Profile before optimizing. Use `benchmarks/profiling/README.md` and retain raw reports, commands, machine metadata, executable hashes, and solver summaries.
- Keep the cuSPARSE backend as the default. Put experimental SpMV or fused backends behind an explicit compile-time or runtime switch with a clear fallback.
- Prefer small changes that reduce launches or device-memory traffic. Do not rewrite SpMV until profiling shows that lower-risk residual and reduction work is insufficient.
- Separate profiling, bottleneck analysis, low-risk optimization, experimental backend work, and final validation into distinct reviewable stages.

## Scope And Validation

- Build optimized CUDA experiments in a separate build directory; never overwrite the pinned baseline executable.
- Store generated benchmark and profiler artifacts outside the repository, under `~/benchmark-results/lp/<host>/cupdlpx/`.
- Do not compare timings from rejected, timed-out, thermally unstable, or differently configured runs.
- Keep performance-only tooling under `benchmarks/profiling/` and tests under `test/`.