# AMD assignment for the roof lamp

AMD owns **20261226-amd-roof11-roof** only. The [previous receipt](https://github.com/M-Gjerde/DifferentiablePointRendering/commit/2e24a8e583dbbd218d30753a753d679826f6cef3) is recorded. Do not run any Living Room job or any other lamp fit from this checkout. NVIDIA owns slim21 roof, AMD completed desk21 and AAU owns open11. Keep existing results.

Keep the same hardware, compiler and training conditions as plain11. The native and training source is unchanged. Reuse the verified HIP module if available. Its SHA-256 is d9f6fe2e2745d8e3331d2fca1e022a7e15cd93ed5448a44dd156a9f2eb977fc3. Set B to the original build directory if reusing the module. Use a fresh output directory and report any concurrent GPU work.

The coordinator owns `experiments/pbdr-dual-20261226`, based on `4219fa09ed6b7f4d3b6b3b4b39d73e6944cddec1`. Check out the exact published handoff commit in a fresh worktree. Record the SHA with `git rev-parse HEAD`. Keep the main checkout unchanged.

The ordered AAU open11 is a different trial. This fit measures whether shuffled views and one path each way meet the speed and quality goals for the lamp. Use [lamp.py](lamp.py) and the [pinned recipe](roof11.json). The dataset root for this command is the ValeDrive **datasets** directory. Wait for all 66 files including the new seed and evaluation assets to sync by hash. Keep the originals read-only.

Run 30,000 updates with 1 forward and 1 adjoint sample per pixel, seeded shuffling without replacement of the 21 views, roulette at bounce 1, three bounces, fixed topology, no MLS and known two-sided emission. The training-only 130,324-point prior comes from 21 stereo views and fitting the fixture and receivers. The runner replaces the exported estimated bulb with the true emitter alone, merges clipped long-exposure channels with the measured short exposure and verifies all merged pixels and camera XML. Data are staged privately inside the assignment folder. The scoring reference is used only by the geometry command. Avoid launching the YAML directly.

## Build and verify

Use the AMD workstation's existing Python environment, HIP-capable AdaptiveCpp, matching LLVM/Clang, ROCm, OpenEXR, Ninja, CMake 3.28+ and HIP-enabled OIDN. See [root build notes](../../../../README.md) for native dependencies. Install the repository Python dependencies including plyfile, NumPy, Open3D, PyYAML, torch and trimesh. CPU torch is sufficient for the point-to-triangle metric. Set ACPP_PREFIX to the AMD installation and choose the matching compilers. Use the existing host's supported AdaptiveCpp target setting if required. The example uses its generic compilation flow.

From the clean handoff worktree root, in Bash, run

```bash
set -euo pipefail
export H="$PWD/python/experiments/known_rooms/dual_20261226"
export D="$HOME/ValeDrive/phd/pbdr/datasets"
export B="$PWD/build-amd-roof11"
export R="$PWD/python/OptimizationOutput/MLS/dual"
export ACPP_VISIBILITY_MASK=hip OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OPENCV_IO_ENABLE_OPENEXR=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$B:$PWD/python" PYTHONDONTWRITEBYTECODE=1
(cd "$D" && sha256sum --quiet -c "$H/roof.sha256")
python -B "$H/lamp.py" verify --assignment roof11 --data "$D"
git submodule update --init --recursive
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${ACPP_PREFIX:-/opt/AdaptiveCpp}" \
  -DCMAKE_C_COMPILER="${CC:-clang-20}" -DCMAKE_CXX_COMPILER="${CXX:-clang++-20}" \
  -DACPP_TARGETS=generic -DBUILD_PYBIND=ON -DPALE_DEFAULT_SURFEL_BUFFERS_ONLY=ON \
  -DPALE_TRAINING_OIDN=ON -DPython3_EXECUTABLE="$(command -v python)"
cmake --build "$B" --target pale --parallel 4
args=(--assignment roof11 --module "$B/pale.so" --data "$D" --root "$R")
python -B "$H/lamp.py" preflight "${args[@]}"
```

If reusing the verified module, set B before exporting PYTHONPATH and skip the submodule and CMake build commands. Check the discrete HIP GPU, OIDN, host resources and aggregate reservations with a generous margin for extraction. Desk21 used 6,989 MiB in KFD. Allow for the larger roof seed and full-mesh export, accounting for the viewer, any other user workloads and reserved starts. Defer the fit if the expected peak does not fit safely. Keep at least 3 GiB GPU headroom for the viewer. Keep results separate from CUDA timings. Report sharing and preserve user priority.

## Single launch and scoring

Check the study deadline (27 December 2026 at 01:51:17 UTC). Allow time for extraction and scoring. Do not repeat a completed fit. The runner reserves a fresh assignment directory, records hashes and memory, then extracts only the final mesh. Keep the same environment.

```bash
mkdir -p "$R/amd-hip"
limit=$((1798334760 - $(date -u +%s)))
test "$limit" -gt 5400
timeout --kill-after=30s "$limit" python -B -u "$H/lamp.py" train "${args[@]}" \
  2>&1 | tee "$R/amd-hip/roof11-$(date -u +%Y%m%dT%H%M%SZ).log"
python -B -u "$H/lamp.py" geometry "${args[@]}"
python -B -u "$H/lamp.py" validation "${args[@]}"
```

Files remain in `$R/amd-hip/20261226-amd-roof11-roof/`. The CD score uses every triangle, five million samples per direction, seed zero, no alignment or filtering. PSNR measures full frames on three validation views at gain 16, raw and OIDN separately at 64 samples. Leave the six test views sealed.

Return one small receipt next to this README in `results/20261226-amd-roof11-roof.json` on `experiments/pbdr-dual-20261226-amd-results`. Include the assignment SHA as an ancestor of your fast-forward. Use desk21 as the receipt template, with 21 views, initial and final counts, training rates after 20 warmups, all-step and last 3k rates, full-mesh CD and directions, peak KFD and card memory, timing, binary, inputs, settings, file hashes, sharing, and `validation_psnr` in place of train_psnr. Omit the Living Room baseline. Keep raw outputs, datasets and binaries off Git. Report any failure stage and existing paths. Keep this assignment reserved until released.
