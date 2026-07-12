# Improved-estimator Release benchmark

`run.py` executes one serial, fixed-attempted-move sample. It supports the
off-diagonal/norm-reweighted and full-Kanamori models plus `tau`, `l`, and
fused `both` output modes. Solver stdout/stderr is captured beside the JSON;
the `F_partition` measurement duration is included when TRIQS verbosity-3
timings can be parsed. Every run explicitly sets
`measure_F_partition_stride=1` when that field exists. A legacy single-key
package without the field already accumulates every event and is recorded as
`measure_F_partition_stride_supported=false`.

The model keys are `offdiag_norm` and `kanamori_full`; `run.py` also accepts
`full-kanamori` as an alias for the latter.

The default output root is `<worktree>/.triqs/benchmark/ie_trace/`.

```sh
unalias python
unalias python3
/opt/homebrew/bin/python3 benchmark/ie_trace/run.py \
  --model offdiag_norm --mode both --seed 34788 \
  --measurement-moves 5000000 --warmup-moves 1000000 --length-cycle 50
```

Run a paired matrix against two installed Release package prefixes. Package order is
interleaved within every model/mode/repetition pair, and fewer than five
repetitions are rejected.

```sh
unalias python
unalias python3
/opt/homebrew/bin/python3 benchmark/ie_trace/matrix.py \
  --baseline-prefix "$OLD_PREFIX" --baseline-module triqs_cthyb \
  --candidate-prefix "$NEW_PREFIX" --candidate-module triqs_cthyb_ie \
  --triqs-prefix "$TRIQS_PREFIX" \
  --repetitions 5
```

Run it twice to collect the three benchmark stages: once for
`single-key` versus `batch`, then again with
`--baseline-label batch --candidate-label fused` and the batch/fused prefixes.
Use the same starting seed and budgets in both invocations.

Summarize the resulting JSONL. The command exits nonzero for failed runs or
failed gates; `--allow-failed-gates` is available for exploratory runs.

```sh
unalias python
unalias python3
/opt/homebrew/bin/python3 benchmark/ie_trace/summarize.py \
  .triqs/benchmark/ie_trace/<single-key-vs-batch>/results.jsonl \
  .triqs/benchmark/ie_trace/<batch-vs-fused>/results.jsonl \
  --output .triqs/benchmark/ie_trace/<run>/summary.json
```

The reported statistics are median, MAD, minimum, and maximum. Gates require
at least 2x batch/single-key measurement speedup, at least 1.5x fusion speedup
for `both`, and no more than 5% regression for single-output measurement or
solver wall time.

## Direct trace-kernel microbenchmark

`trace_kernel.cpp` isolates the trace algorithm from Monte Carlo moves. It
builds one deterministic 96-node configuration, checks every batched physical
trace against the path-only `try_replace/compute/cancel` oracle with relative
tolerance `1e-11`, then alternates both timing orders. It emits JSON lines for
validation, every repetition, and the median speedup; exit status is zero only
when the median speedup is at least 2x. At least five repetitions are required.

Build against an installed Release package without modifying the top-level
project:

```sh
cmake -S benchmark/ie_trace -B .triqs/benchmark/ie_trace/kernel-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/homebrew/opt/llvm/bin/clang++ \
  -DCTHYB_PACKAGE_NAME=triqs_cthyb_ie \
  -DPython_EXECUTABLE=/opt/homebrew/bin/python3 \
  -DPython_INCLUDE_DIR=/opt/homebrew/opt/python@3.14/Frameworks/Python.framework/Versions/3.14/include/python3.14 \
  -DPython_LIBRARY=/opt/homebrew/opt/python@3.14/Frameworks/Python.framework/Versions/3.14/lib/libpython3.14.dylib \
  -DPython_NumPy_INCLUDE_DIR="$TRIQS_NUMPY_INCLUDE" \
  -DCMAKE_PREFIX_PATH="$IE_PREFIX;$TRIQS_PREFIX"
cmake --build .triqs/benchmark/ie_trace/kernel-build -j 8
.triqs/benchmark/ie_trace/kernel-build/trace_kernel --repetitions 7
```

For a drop-in installation, use `-DCTHYB_PACKAGE_NAME=triqs_cthyb` and place
that installation first in `CMAKE_PREFIX_PATH`.
