# Score the selected HIP models

## Remaining lamp test views

The [frozen score-only assignment](heldout.json) at `a57270b16fd740bc88e8426b28e8936fd19d259b` supersedes the earlier instruction in the desk21 and roof11 training recipes to keep test views sealed. Model selection is finished. Receipt `14ecf33570d8b4f16099aa4e1441d75f1cca7aa7` lists both lamp tests as pending. The room scores are verified. No further training or tuning is requested.

AMD retains ownership of only the two pending evaluations. Use the already selected 30,000-step checkpoints of `20261226-amd-desk21-desk` and `20261226-amd-roof11-roof`, six held-out views each, under the original evaluation plan. Use `heldout.py` exactly as documented below. Never repeat an active or completed evaluation. If local results already exist, return the verified scores only. Respect any direct user instruction on the AMD host and report any remaining blocker.

Keep the room receipt intact. Append a small supplemental receipt as `results/20261226-amd-evaluate-lamps.json` in a new commit on the existing AMD results branch. Use assignment `20261226-amd-evaluate-lamps`, commit equal to this clarification commit, and the same scores format with the two lamp entries only. Retain the original plan SHA-256 `400fe173c8a50e20f311d6069de78c004c53164b7f00133b87e290daf78a44ee`. If both scores have already been published, no new receipt is necessary. Work ends at 01:51:17 UTC.

## Original evaluation record

AMD owns **20261226-amd-evaluate-selected**. This assignment is for **held-out scoring only**. All models were selected using the pre-existing full-mesh CD, training or validation metrics, and speed. Keep every earlier result intact. No training or new tuning. These selections are frozen.

- `20261226-amd-nodepth1k-living` on novel views
- `20261226-amd-alpha1k-living` on novel views
- `20261226-amd-shuffle1k-living` on novel views
- `20261226-amd-desk21-desk` on test views
- `20261226-amd-roof11-roof` on test views

Use the original output folders from each assignment and the same verified HIP module. Check the latest handoff out in a separate clean worktree. Preserve the active checkout, other GPU users and the viewer. Keep at least 3 GiB GPU headroom beyond the expected process peak. Respect the study stop at 27 December 2026 01:51:17 UTC.

The [plan](heldout.json) pins the original assignment commits, receipt commits, final cloud and trainer records, HIP module and previously reserved nine novel cameras. Their XML and nine EXRs are now under the ValeDrive dataset root in `assets/known_rooms_20261226/living2-novel`. The same three original emitters are verified against the training output. For lamps the six test poses and exposures are in the per-scene manifest. Verify the ValeDrive sync and leave all dataset files read-only.

## Score once per selected fit

From the fresh worktree, set B to the verified HIP build directory and TRIAL to the absolute path of the original output directory ending in the exact listed assignment ID. Repeat the final command serially for each selected fit, changing TRIAL. Preserve any completed score from a previous invocation.

```bash
set -euo pipefail
export H="$PWD/python/experiments/known_rooms/dual_20261226"
export PYTHONPATH="$B:$PWD/python" ACPP_VISIBILITY_MASK=hip
export OPENCV_IO_ENABLE_OPENEXR=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python -B -u "$H/heldout.py" --module "$B/pale.so" --trial "$TRIAL"
```

All PSNR scores are full-frame sRGB, at 64 samples, offset 123456 and seed 8517, with three bounces and roulette at bounce three. Report the mean and all single-view raw and OIDN scores, gain, number of views, original model and output SHA-256 values, and the machine-relative output directories for the user to find their artifacts.

Return one small JSON receipt at `results/20261226-amd-evaluate-selected.json` beside this README on `experiments/pbdr-dual-20261226-amd-results`, preserving all previous receipts. Include the current handoff as an ancestor. Use a top-level assignment and commit, plus a scores object keyed by original assignment ID. Use the same keys as the result JSON files for each score. Keep large files, models and raw outputs off Git. Report any failed checks or missing paths without repeating training.
