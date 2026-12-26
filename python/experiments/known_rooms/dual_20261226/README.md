# AMD assignment for Living Room 2

AMD owns **20261226-amd-rate200-living** only. The [last receipt](https://github.com/M-Gjerde/DifferentiablePointRendering/commit/af0d018d4d273c31999328ba2c1a879d3ce31a76) is already recorded. Do not duplicate any previous trial. NVIDIA owns interval11 and AAU owns open1k.

This is the direct control for Magnus’s 1,000-step densification suggestion. Compare with growth1k on the same RX 7900 XTX using the original round-robin order. Change only densification_interval from 1,000 to 200. Keep the gradient ramp, 12k topology freeze, pruning and every other setting identical. Count the growth steps and check how point count and update rate evolve. The model may grow larger here. Reserve conservatively for training and export with at least 3 GiB left free and preserve viewer priority. Keep all completed outputs including desk21 for subsequent held-out scoring.

Keep the same hardware, compiler and training conditions as plain11. The native and training source is unchanged. Reuse the verified HIP module if available. Its SHA-256 is d9f6fe2e2745d8e3331d2fca1e022a7e15cd93ed5448a44dd156a9f2eb977fc3. Set B to the original build directory if reusing the module. Use a fresh output directory and report any concurrent GPU work.

The coordinator owns `experiments/pbdr-dual-20261226`, based on `4219fa09ed6b7f4d3b6b3b4b39d73e6944cddec1`. Check out the exact published handoff commit in a fresh worktree. Record the SHA with `git rev-parse HEAD`. Keep the main checkout unchanged.

Run one full 30,000-step fit from the original 1,989 positions and colors of 2DGS job 1258592. The reference CD ×100 is 10.9497669 (10.9329642 reconstruction to reference, 10.9665696 reverse). All 84 original 500 × 500 EXRs, supplied XML and three fixed mesh lights are required. No extra seeds, stereo, planes, masks or learned emitters. MLS loss and diagnostics are off. Use 1 forward and 1 adjoint samples, three bounces and roulette from bounce 1. Freeze topology after step 12,000. Only the dataset path differs from the sealed rate200 YAML. See [assignment](rate200.json) for the source and scoring hashes.

## Build and verify

Use the AMD workstation's existing Python environment, HIP-capable AdaptiveCpp, matching LLVM/Clang, ROCm, OpenEXR, Ninja, CMake 3.28+ and HIP-enabled OIDN. See [root build notes](../../../../README.md) for native dependencies. Install the repository Python dependencies including plyfile, NumPy, Open3D, PyYAML, torch and trimesh. CPU torch is sufficient for the point-to-triangle metric. Set ACPP_PREFIX to the AMD installation and choose the matching compilers. Use the existing host's supported AdaptiveCpp target setting if required. The example uses its generic compilation flow.

From the clean handoff worktree root, in Bash, run

```bash
set -euo pipefail
export H="$PWD/python/experiments/known_rooms/dual_20261226"
export D="$HOME/ValeDrive/phd/pbdr/datasets/blender/living_room_pbdr_2"
export B="$PWD/build-amd-rate200"
export R="$PWD/python/OptimizationOutput/MLS/dual"
export ACPP_VISIBILITY_MASK=hip OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OPENCV_IO_ENABLE_OPENEXR=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$B:$PWD/python" PYTHONDONTWRITEBYTECODE=1
(cd "$D" && sha256sum --quiet -c "$H/living.sha256")
python -B "$H/run.py" verify --data "$D"
git submodule update --init --recursive
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${ACPP_PREFIX:-/opt/AdaptiveCpp}" \
  -DCMAKE_C_COMPILER="${CC:-clang-20}" -DCMAKE_CXX_COMPILER="${CXX:-clang++-20}" \
  -DACPP_TARGETS=generic -DBUILD_PYBIND=ON -DPALE_DEFAULT_SURFEL_BUFFERS_ONLY=ON \
  -DPALE_TRAINING_OIDN=ON -DPython3_EXECUTABLE="$(command -v python)"
cmake --build "$B" --target pale --parallel 4
args=(--module "$B/pale.so" --data "$D" --root "$R")
python -B "$H/run.py" preflight "${args[@]}"
```

All 91 hashes must match the [ValeDrive manifest](living.sha256) before training. Wait for sync if a file is missing. Keep ValeDrive read-only. Verify the selected HIP device is the discrete GPU, leave at least 3 GiB GPU headroom after expected growth, allow ample host RAM and disk for extraction, and preserve viewer priority. Keep AMD timings separate from CUDA, reporting other concurrent GPU work. Stop if HIP or OIDN is unavailable.

## Single launch and scoring

Check the study deadline (27 December 2026 at 01:51:17 UTC) and allow time for extraction and scoring. Do not retry a completed fit. The runner creates a new, exclusive assignment directory, records hashes and memory, then extracts just the final mesh after releasing the optimizer. Keep the same environment in this shell.

```bash
mkdir -p "$R/amd-hip"
limit=$((1798334760 - $(date -u +%s)))
test "$limit" -gt 5400
timeout --kill-after=30s "$limit" python -B -u "$H/run.py" train "${args[@]}" \
  2>&1 | tee "$R/amd-hip/rate200-$(date -u +%Y%m%dT%H%M%SZ).log"
python -B -u "$H/run.py" geometry "${args[@]}"
python -B -u "$H/run.py" rgb "${args[@]}"
```

Results live in `$R/amd-hip/20261226-amd-rate200-living/`. The CD score uses all final triangles, five million surface samples each way, seed zero, no alignment or filtering. PSNR averages the 84 full-frame sRGB scores, raw and OIDN separately at 64 samples. This is a HIP evaluation. Report training rates after 20 warmups, all-step and last 3k rates. Memory CSV samples KFD process counters and whole-card VRAM every 500 ms. Label them separately.

Return only a small receipt (assignment ID, commit and module hashes, GPU, sharing status, times, peak memory, final count, both CD directions, CD and raw/denoised PSNR) in `results/20261226-amd-rate200-living.json` next to this README on `experiments/pbdr-dual-20261226-amd-results`. Preserve the previous receipt. Include this new handoff commit as an ancestor of your results update and fast-forward your results branch. Keep logs, outputs, datasets and binaries off Git. Report failures with the last completed stage and any existing paths. The original assignment stays reserved to AMD until released by the coordinator.
