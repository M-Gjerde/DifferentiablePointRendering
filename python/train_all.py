#!/usr/bin/env python3
"""Run PBdR sequentially. Run these commands from the repository root.

    python python/train_all.py --all --dry-run
    python python/train_all.py --all
    python python/train_all.py --specular --scenes horse
    python python/train_all.py --stanford-orb --spp 8 16

The 12-scene benchmark reads config/train_all.yaml. Stanford-ORB uses masks,
specular uses no masks. A shared training YAML supplies renderer_settings.path_samples
and adjoint_spp. Use --spp to override both. A shared mask-free YAML keeps its alpha
weight for specular, where alpha only updates opacity. For Stanford-ORB the
same preset uses the ORB mask weight (0.1) and geometric mask gradients.
Use main.py for experiments that override this benchmark mask policy.
Each batch snapshots its presets under OptimizationOutput/MLS.
Without a benchmark flag the original *_pbdr dataset launcher is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

PYTHON_DIR = Path(__file__).resolve().parent
SCENES = ("horse", "teapot", "workbench", "dragon", "plant", "restaurant")
ORB_SCENES = ("cactus", "baking", "ball", "blocks", "chips", "curry", "teapot", "gnome")
SPECULAR_SCENES = ("horse", "dragon", "plant", "teapot")
DATA_ROOT = Path.home() / "ValeDrive/phd/pbdr/datasets"
BATCH_CONFIG = PYTHON_DIR.parent / "config/ggx_bounded_relative_default.yaml"


def check_scene(dataset: Path, masked: bool) -> int:
    def require(path):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty input: {path}")

    for name in ("scene.xml", "points.ply", "gt.ply"):
        require(dataset / name)
    sensors = ET.parse(dataset / "scene.xml").findall("sensor")
    if not sensors:
        raise ValueError(f"No training cameras in {dataset}")
    for sensor in sensors:
        camera = sensor.attrib["id"]
        size = {item.get("name"): item.get("value") for item in sensor.findall("film/integer")}
        if (size.get("width"), size.get("height")) != ("500", "500"):
            raise ValueError(f"Expected 500x500 for {dataset}/{camera}")
        require(dataset / "images/exposure_0ev" / f"{camera}.exr")
        if masked:
            require(dataset / "opacity_masks" / f"{camera}.alpha.npz")
    return len(sensors)


def check_output(root, output):
    # main.py clears its output directory. Never reuse one, even through a symlink.
    if output.exists() or output.is_symlink() or output.resolve() != output or root not in output.parents:
        raise ValueError(f"Refusing to overwrite or redirect {output}")


def training_env():
    env = os.environ.copy()
    # Use the same native module as the local GGX runs, ahead of older site packages.
    build = PYTHON_DIR.parent / "tools/realtime_viewer/cmake-build-release/pale-training"
    if (build / "pale.so").is_file():
        paths = [str(build), str(PYTHON_DIR), env.get("PYTHONPATH", "")]
        env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
        env.setdefault("ACPP_VISIBILITY_MASK", "cuda")
    return env


def run_benchmark(args, selected, root):
    import yaml
    from config import parse_args

    if args.overwrite:
        raise ValueError("Benchmark runs require fresh outputs")
    config = args.batch_config.expanduser().resolve()
    files = {"train_all.yaml": config.read_bytes()}
    settings = yaml.safe_load(files["train_all.yaml"])
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a training preset or dataset preset list in {config}")
    # Accept a single training YAML, or the original batch file with separate presets.
    separate = set(settings) == {"spp", "stanford_orb", "specular"}
    if separate:
        forward = backward = settings["spp"]
    else:
        renderer = settings.get("renderer_settings", {})
        forward = renderer.get("path_samples", 8)
        backward = renderer.get("adjoint_spp", forward)
    budgets = [(n, n) for n in args.spp] if args.spp else [(forward, backward)]
    if any(type(s) is not int or not 1 <= s <= 65536 for pair in budgets for s in pair):
        raise ValueError("SPP must be an integer in [1, 65536]")

    base = args.dataset_root.expanduser().resolve() if args.dataset_root else None
    data = base if args.all and base else DATA_ROOT
    groups = {}
    if args.all or args.stanford_orb:
        folder = data / "stanford-orb/output" if args.all or not base else base
        groups["stanford_orb"] = (folder, ORB_SCENES)
    if args.all or args.specular:
        folder = data / "synthetic/specular" if args.all or not base else base
        groups["specular"] = (folder, SPECULAR_SCENES)
    if selected and set(selected) - {s for _, scenes in groups.values() for s in scenes}:
        raise ValueError(f"Unknown scene for this benchmark: {selected}")

    cases = []
    for group, (folder, scenes) in groups.items():
        folder = folder.resolve()
        if root.is_relative_to(folder) or folder.is_relative_to(root):
            raise ValueError("Output root must be separate from input roots")
        masked = group == "stanford_orb"
        preset, frozen = config, root / "train_all.yaml"
        if separate:
            preset = (config.parent / settings[group]).resolve()
            frozen = root / f"{group}.yaml"
            files[frozen.name] = preset.read_bytes()
        for scene in selected or scenes:
            if scene not in scenes:
                continue
            dataset = folder / scene if masked else folder / scene / "visible"
            cameras = check_scene(dataset, masked)
            cases.append((group, scene, dataset, cameras, masked, preset, frozen))

    status = root / "status.json"
    for entry in (*files, "status.json", "logs"):
        check_output(root, root / entry)
    jobs = []
    for spp, adjoint in dict.fromkeys(budgets):
        label = f"{spp}spp" if spp == adjoint else f"{spp}x{adjoint}spp"
        for group, scene, dataset, cameras, masked, preset, frozen in cases:
            output = root / label / group / scene
            check_output(root, output)
            argv = ["--config", str(preset), "-s", str(dataset), "-o", str(output),
                    "--use-opacity-masks" if masked else "--no-use-opacity-masks",
                    "--no-alpha-loss-black-background", "--forward-spp", str(spp), "--adjoint-spp", str(adjoint)]
            # RGB targets implicitly have alpha=1. Keep that loss off geometry
            # to avoid rewarding footprint growth into empty space.
            argv.append("--no-alpha-loss-opacity-only" if masked else "--alpha-loss-opacity-only")
            if masked and not separate and not settings.get("use_opacity_masks", False):
                argv.extend(["--alpha-loss-weight", str(args.orb_alpha_weight)])
            cfg = parse_args(argv=argv)
            if cfg.checkpoint or cfg.scene_xml_is_explicit or cfg.pointcloud_ply_is_explicit:
                raise ValueError(f"Use a dataset-based preset without an initialization override: {preset}")
            if not args.dry_run:
                argv[1] = str(frozen)
            command = [sys.executable, "-u", str(PYTHON_DIR / "main.py"), *argv]
            jobs.append(dict(dataset=group, scene=scene, spp=spp, adjoint_spp=adjoint, masks=masked,
                             alpha_loss_weight=cfg.alpha_loss_weight, cameras=cameras,
                             alpha_loss_opacity_only=cfg.alpha_loss_opacity_only,
                             state="queued", output=str(output), command=command))
            if args.dry_run:
                print(shlex.join(command))
    if args.dry_run:
        return 0

    (root / "logs").mkdir(parents=True)
    for name, contents in files.items():
        with (root / name).open("xb") as file:
            file.write(contents)

    def save_status():
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps(jobs, indent=2) + "\n")
        tmp.replace(status)

    save_status()
    env = training_env()
    print(f"{len(jobs)} runs. Progress: {status}", flush=True)
    for i, job in enumerate(jobs, 1):
        output = Path(job["output"])
        check_output(root, output)
        for name, contents in files.items():
            if (root / name).read_bytes() != contents:
                raise ValueError(f"Frozen preset changed: {root / name}")
        output.parent.mkdir(parents=True, exist_ok=True)
        log = root / "logs" / f"{output.parents[1].name}-{job['dataset']}-{job['scene']}.log"
        print(f"[{i}/{len(jobs)}] {job['dataset']}/{job['scene']} at {job['spp']} spp. Log: {log}", flush=True)
        job.update(state="running", log=str(log), started=datetime.now().astimezone().isoformat())
        save_status()
        with log.open("xb") as file:
            result = subprocess.run(job["command"], cwd=PYTHON_DIR, env=env, stdout=file, stderr=subprocess.STDOUT)
        complete = result.returncode == 0 and all(
            (output / name).is_file() for name in ("points_final.ply", "mesh/fuse.ply"))
        job.update(state="completed" if complete else "failed", exit_code=result.returncode,
                   finished=datetime.now().astimezone().isoformat())
        save_status()
        print(f"{job['scene']} {job['state']}", flush=True)
    return int(any(job["state"] != "completed" for job in jobs))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Run all eight Stanford-ORB and four specular scenes.")
    group.add_argument("--stanford-orb", action="store_true", help="Run only masked Stanford-ORB.")
    group.add_argument("--specular", action="store_true", help="Run only mask-free specular.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scenes", nargs="+", help="Scene names. With --all, teapot selects both datasets.")
    selection.add_argument("--datasets", help="Comma-separated scene names.")
    parser.add_argument("--batch-config", type=Path, help="Override config/train_all.yaml.")
    parser.add_argument("--orb-alpha-weight", type=float, default=0.1,
                        help="ORB mask weight when using a shared mask-free training preset (default 0.1).")
    parser.add_argument("--spp", type=int, nargs="+", help="Override batch SPP. One complete pass per value.")
    parser.add_argument("--dataset-root", type=Path, help="For --all use the parent of stanford-orb/ and synthetic/. "
                        "For a single benchmark use the directory containing its scenes.")
    parser.add_argument("--ground-truth-root", type=Path, default=Path("~/phd/models/gt"))
    parser.add_argument("--output-root", type=Path, help="Relative to the python directory unless absolute.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print commands only.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing legacy outputs only.")
    args = parser.parse_args(argv)
    benchmark = args.all or args.stanford_orb or args.specular
    raw = args.scenes if args.datasets is None else args.datasets.split(",")
    selected = list(dict.fromkeys(s.strip() for s in raw or [] if s.strip()))
    if (raw is not None and not selected) or any(Path(s).name != s or s in {".", ".."} for s in selected):
        parser.error("--scenes/--datasets must contain simple scene names")
    default = Path("OptimizationOutput/work_3")
    if benchmark:
        default = Path("OptimizationOutput/MLS") / datetime.now().strftime("pbdr-%Y%m%d-%H%M%S")
    output_root = (PYTHON_DIR / (args.output_root or default).expanduser()).resolve()
    if benchmark:
        import yaml
        args.batch_config = args.batch_config or BATCH_CONFIG
        try:
            return run_benchmark(args, selected, output_root)
        except (ValueError, OSError, ET.ParseError, yaml.YAMLError) as error:
            parser.error(str(error))

    if args.spp or args.batch_config:
        parser.error("--spp and --batch-config require --all, --specular or --stanford-orb")
    scenes = selected or SCENES
    dataset_root = (args.dataset_root or Path("~/phd/datasets")).expanduser().resolve()
    gt_root = args.ground_truth_root.expanduser().resolve()
    for inputs in (dataset_root, gt_root):
        if output_root.is_relative_to(inputs) or inputs.is_relative_to(output_root):
            parser.error("Output root must be separate from input roots")

    commands = []
    for scene in scenes:
        dataset = dataset_root / f"{scene}_pbdr"
        gt = gt_root / f"{scene}.ply"
        output = output_root / scene
        for path in (dataset / "scene.xml", dataset / "points.ply", gt):
            if not path.is_file() or path.stat().st_size == 0:
                parser.error(f"Missing or empty input: {path}")
        if not (dataset / "images").is_dir():
            parser.error(f"Missing images directory: {dataset / 'images'}")
        if output.is_symlink() or (output.exists() and not args.overwrite):
            parser.error(f"Output already exists: {output}; choose another root or use --overwrite")
        command = [sys.executable, "-u", str(PYTHON_DIR / "main.py"),
                   "-s", str(dataset), "-o", str(output), "--ground-truth", str(gt)]
        if scene == "restaurant":
            command.extend(["--mesh-extraction-mesh-res", "1024"])
        commands.append(command)

    for scene, command in zip(scenes, commands):
        print(f"\n{scene}: {shlex.join(command)}", flush=True)
        if not args.dry_run:
            # Inherit the terminal, native-module environment, and metrics-window settings.
            result = subprocess.run(command, cwd=PYTHON_DIR)
            if result.returncode:
                print(f"{scene} failed (exit {result.returncode}); stopping the series.", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
