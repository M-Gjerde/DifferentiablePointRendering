"""Timed CPU/headless viewer soak. Never attaches to real reconstruction runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=1800)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--build-fuzz", action=argparse.BooleanOptionalAction, default=True,
                        help="Build ASan/UBSan helper fuzzers against the configured viewer's ImGui library")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    artifacts = args.artifacts.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    build = repository / "tools/realtime_viewer/cmake-build-release"
    fuzzers = dict(ui_fuzz_asan=Path("/tmp/pale_viewer_ui_fuzz"),
                   stream_fuzz_asan=Path("/tmp/pale_viewer_stream_fuzz"))
    if args.build_fuzz:
        library=build / "libimgui.a"
        if not library.exists():
            raise SystemExit("Build the realtime viewer first (missing libimgui.a)")
        for label,source in (("ui_fuzz_asan","test/test_viewer_ui_fuzz.cpp"),
                             ("stream_fuzz_asan","test/test_viewer_stream_fuzz.cpp")):
            executable=artifacts/label
            command=["clang++-22","-std=c++20","-O1","-g","-fsanitize=address,undefined",
                     "-fno-omit-frame-pointer","-I.",f"-I{build/'_deps/imgui-src'}",source,
                     str(library),"-pthread","-lGL","-o",str(executable)]
            subprocess.run(command,cwd=repository,check=True)
            fuzzers[label]=executable
    start = time.monotonic()
    state = dict(started_at=now(), requested_seconds=args.duration, elapsed_seconds=0,
                 cycles=0, checks=0, failures=0, timeouts=0, outcomes={}, phase="running")
    (artifacts / "metadata.json").write_text(json.dumps(dict(repository=str(repository), **state), indent=2))

    def save():
        state["elapsed_seconds"] = round(time.monotonic() - start, 2)
        state["child_max_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        temporary = artifacts / "status.tmp"
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(artifacts / "status.json")

    def check(label, command, timeout=30, extra_env=None):
        before = time.monotonic()
        env = os.environ.copy()
        env.update(ASAN_OPTIONS="detect_leaks=0:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        if extra_env:
            env.update(extra_env)
        try:
            process = subprocess.Popen(command, cwd=repository, env=env, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                output,_=process.communicate(timeout=timeout)
                code=process.returncode
            except subprocess.TimeoutExpired:
                # All commands here are our test fixtures. Stop their private
                # process group too, rather than orphaning a paused fake worker.
                os.killpg(process.pid,signal.SIGKILL)
                output,_=process.communicate()
                code=124
                state["timeouts"]+=1
        except subprocess.TimeoutExpired as error:
            code, output = 124, str(error.stdout or "")
            state["timeouts"] += 1
        state["checks"] += 1
        state["outcomes"][label] = state["outcomes"].get(label, 0) + 1
        event = dict(at=now(), elapsed=round(time.monotonic()-start, 3), cycle=state["cycles"],
                     label=label, seconds=round(time.monotonic()-before, 3), code=code,
                     command=[str(part) for part in command])
        with (artifacts / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(event)+"\n")
        if code:
            state["failures"] += 1
            (artifacts / f"failure_{state['checks']:06d}_{label}.log").write_text(output)
            print("FAIL", json.dumps(event), flush=True)
        elif output:
            with (artifacts / "checks.log").open("a") as stream:
                stream.write(f"[{state['cycles']}:{label}] {output.rstrip()}\n")
        save()

    print("START", json.dumps(state), flush=True)
    save()
    last_report = 0
    next_optimizer = 0
    while time.monotonic() - start < args.duration:
        state["cycles"] += 1
        seed = 0xC0DE0000 + state["cycles"]
        for label, executable in (("layout", build / "PaleViewerViewportLayout"),
                                  ("axes", build / "PaleViewerMetricsAxes"),
                                  ("integration", build / "PaleViewerTrainingIntegration"),
                                  ("lifecycle", Path("/tmp/pale_training_process_test"))):
            if executable.exists():
                check(label, [str(executable), str(repository)] if label == "integration" else [str(executable)])
        for label, executable in fuzzers.items():
            if executable.exists():
                check(label, [str(executable), str(seed), "1500"], timeout=45)
        for label,executable in (("async_work",Path("/tmp/test_viewer_responsive_work")),
                                 ("preview_recovery",Path("/tmp/test_viewer_preview_recovery")),
                                 ("device_allocation",Path("/tmp/test_device_allocation")),
                                 ("viewport_texture",Path("/tmp/test_viewport_texture")),
                                 ("live_packet_lease",build/"PaleViewerLivePacketLease")):
            if executable.exists():
                check(label,[str(executable)])
        elapsed = time.monotonic() - start
        interpreter = Path("/home/magnus-desktop/miniconda3/envs/pale/bin/python")
        if elapsed >= next_optimizer and interpreter.exists():
            check("optimizer_cpu", [str(interpreter), "-m", "unittest", "discover", "-s", "test",
                  "-p", "test_viewer_training_optimizer.py", "-v"], timeout=60,
                  extra_env=dict(ACPP_APPDB_DIR=str(artifacts / "jit"), ACPP_VISIBILITY_MASK="omp",
                                 PALE_RUN_TRAINING_SMOKE="1", PYTHONPATH="cmake-build-pybind:python"))
            next_optimizer = elapsed + 300
        if elapsed - last_report >= 30:
            print("PROGRESS", json.dumps(state), flush=True)
            last_report = elapsed
    state["phase"] = "complete"
    state["finished_at"] = now()
    save()
    print("COMPLETE", json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
