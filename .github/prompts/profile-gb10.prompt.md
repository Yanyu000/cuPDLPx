---
name: Profile cuPDLPx on GB10
description: 'Run Phase 1 profiling only for cuPDLPx on GB10 and produce reproducible bottleneck evidence without changing solver code.'
argument-hint: 'Optional: executable path, output label, sizes, or time limit'
agent: agent
---

Use the `cuda-performance` skill and execute Phase 1 only.

Start with:

```bash
python3 benchmarks/profiling/profile_gb10.py check
```

Then use `benchmarks/profiling/README.md` to collect or inspect:

- end-to-end solve time and iteration count for small, medium, and large LPs;
- normalized time per PDHG evaluation block;
- CUDA Graph replay and surrounding overhead;
- `Ax` and `A^T y` cuSPARSE activity, without inventing attribution when ranges are ambiguous;
- residual/fixed-point kernels and cuBLAS norm/dot/reduction activity;
- memory bandwidth indicators from Nsight Systems GPU metrics or targeted Nsight Compute runs.

Do not edit solver, CUDA, CMake, public API, or test logic. Do not implement an optimization. Generated reports belong under `~/benchmark-results`, not in Git.

Return:

1. A short, falsifiable bottleneck hypothesis.
2. Every exact command run and the artifact directory.
3. A measured time breakdown with explicit unknown/unattributed time.
4. Files/functions likely to change in a later phase.
5. A go/no-go decision and acceptance criteria for Phase 2.