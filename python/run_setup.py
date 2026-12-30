from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from terminal_output import print_status
from config import OptimizationConfig
from io_utils import configure_paths_from_dataset_folder, dataset_image_directory, resolve_output_dir, save_run_config


def _format_camera_summary(camera_ids: list[str]) -> str:
    count = len(camera_ids)
    if count <= 6:
        return f"{count}: {', '.join(camera_ids)}"

    preview = ", ".join((*camera_ids[:3], "…", *camera_ids[-3:]))
    return f"{count}: {preview}"


def _recreate_output_dir(output_dir: Path) -> Path:
    output_dir = output_dir.expanduser().resolve()
    if output_dir in {Path("/"), Path.home().resolve(), Path.cwd().resolve()}:
        raise ValueError(f"Refusing to delete unsafe output directory: {output_dir}")

    if output_dir.exists():
        if not output_dir.is_dir():
            raise NotADirectoryError(f"Output path exists but is not a directory: {output_dir}")
        print_status(f"Clearing existing output directory: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True)
    return output_dir


def _copy_scene_xml(scene_xml: str | Path, output_dir: Path) -> None:
    source = Path(scene_xml).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Scene XML file does not exist: {source}")

    destination = output_dir / source.name
    shutil.copy2(source, destination)
    # Generated lamp meshes live beside scene.xml. Viewer snapshots may have
    # made those same references absolute. Keep each saved run self-contained.
    tree = ET.parse(source, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    shapes = tree.findall("shape[@pbdr_generated='mesh_emitter']")
    changed = False
    for shape in shapes:
        node = shape.find("string[@name='filename']")
        if node is None:
            raise ValueError(f"Missing fixed mesh filename in {source}")
        mesh = source.parent / node.attrib["value"]
        local = Path("emitters") / mesh.name
        target = output_dir / local
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(mesh, target)
        if node.get("value") != local.as_posix():
            node.set("value", local.as_posix())
            changed = True
    if shapes:
        # Resume loads this XML. Other geometry and textures may live next to
        # the original scene, or use paths relative to the assets directory.
        fixed = {s.find("string[@name='filename']") for s in shapes}
        for node in tree.iter("string"):
            if node in fixed or node.get("name") != "filename":
                continue
            path = Path(node.get("value", ""))
            if not path.is_absolute() and (source.parent / path).is_file():
                node.set("value", str((source.parent / path).resolve()))
                changed = True
    if changed:
        tree.write(destination, encoding="utf-8", xml_declaration=True)
    print_status(f"Copied scene XML       : {destination}")


def _emitter_scene(scene_xml: str | Path) -> ET.ElementTree:
    """Keep calibration, excluding fixed lights and geometry that could explain the target."""
    source = Path(scene_xml).expanduser().resolve()
    root = ET.parse(source).getroot()
    sensors = root.findall("sensor")
    if not sensors:
        raise ValueError(f"Emitter reconstruction requires camera sensors in {source}")
    root[:] = sensors
    return ET.ElementTree(root)


def _extract_emitter_mesh(config: OptimizationConfig, points: Path, target: Path) -> None:
    """Run the standard TSDF extractor against the lamp's cameras, in private output."""
    from fixed_emitters import emitter_run
    from run_config import load_run_config, write_run_config
    from training import extract_mesh_from_point_cloud
    from viewer_mesh_export import ascii_surfel_copy

    run = emitter_run(points)
    saved = load_run_config(run)
    settings = saved.get("optimization_config") or {}
    print_status(f"Extracting fixed emitter mesh from {points}", flush=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        # A relocated emitter run may still record its original absolute scene path.
        saved.update(scene_xml=str(run / "scene.xml"), assets_root=str(config.assets_root))
        write_run_config(work, saved)
        extraction = replace(
            config, output_dir=work, mesh_export_learned_normals=False, mesh_tsdf_settings=None,
            mesh_extraction_depth_key=settings.get("mesh_extraction_depth_key", "front_depth"),
            mesh_extraction_mesh_res=settings.get("mesh_extraction_mesh_res", 2048),
            mesh_extraction_num_cluster=settings.get("mesh_extraction_num_cluster", 0),
            mesh_extraction_use_slab_consensus=settings.get("mesh_extraction_use_slab_consensus"),
            mesh_extraction_median_depth_retain_last_hit=settings.get("mesh_extraction_median_depth_retain_last_hit", False),
        )
        cloud = ascii_surfel_copy(points, work / "points.ply")
        # Keep the raw fusion, diagnostic images and temporary asset registry
        # out of the scene run. Only the final triangle mesh is needed.
        mesh = extract_mesh_from_point_cloud(extraction, cloud, work / "mesh", "[Emitter]",
                                             working_directory=work)
        if mesh is None:
            log = target.parent / "extraction.log"
            shutil.copy2(work / "mesh/extraction.log", log)
            raise RuntimeError(f"Emitter mesh extraction failed. See {log} or select Surfels.")
        mesh.replace(target)


def prepare_run(config: OptimizationConfig) -> None:
    configure_paths_from_dataset_folder(config)
    config.assets_root = Path(config.assets_root).expanduser().resolve()

    if config.mesh_tsdf_settings is not None:
        config.mesh_tsdf_settings = Path(config.mesh_tsdf_settings).expanduser().resolve()
        if not config.mesh_tsdf_settings.is_file():
            raise FileNotFoundError(f"--mesh-tsdf-settings does not exist: {config.mesh_tsdf_settings}")

    if config.ground_truth is not None:
        config.ground_truth = config.ground_truth.expanduser().resolve()
        if not config.ground_truth.is_file():
            raise FileNotFoundError(f"--gt does not exist: {config.ground_truth}")

    output_root = resolve_output_dir(
        config.output_dir,
        output_dir_is_explicit=config.output_dir_is_explicit,
    )
    run_name = (
        f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_"
        f"lr{config.learning_rate_position:.3g}_"
        f"it{config.iterations}_{Path(config.scene_xml).stem}"
    )
    config.output_dir = output_root if config.output_dir_is_explicit else output_root / run_name
    if config.output_dir_is_explicit:
        run_name = config.output_dir.name

    if config.viewer_session is not None and config.output_dir.exists() and any(config.output_dir.iterdir()):
        raise ValueError(f"Viewer launches require a fresh output directory: {config.output_dir}")
    if config.mesh_tsdf_settings is not None and config.mesh_tsdf_settings.is_relative_to(config.output_dir.resolve()):
        raise ValueError("--mesh-tsdf-settings must be outside the output directory cleared at startup")
    filtered_scene = fixed = emitter_mesh = None
    if config.emitter_reconstruction or config.emitter_reconstruction_output is not None:
        sources = [dataset_image_directory(config.dataset_path), config.dataset_path / "masks",
                   config.scene_xml, config.pointcloud_ply]
        if config.emitter_reconstruction:
            filtered_scene = _emitter_scene(config.scene_xml)
        else:
            from fixed_emitters import EMITTER_MESH, prepare_fixed_emitters, restore_mesh_emitter, scene_without_mesh_emitters
            sources.append(config.emitter_reconstruction_output)
            if config.checkpoint is None:
                fixed = prepare_fixed_emitters(config.scene_xml, config.pointcloud_ply,
                                               config.emitter_reconstruction_output, config.assets_root,
                                               representation=config.emitter_representation,
                                               response_matrix=config.renderer_settings.emitter_response_matrix)
                config.emitter_reconstruction_output = fixed.emitter_ply
                sources.append(fixed.emitter_ply)
                emitter_mesh = fixed.mesh_ply
            else:
                # Even with an explicit scene override, use only the saved lighting.
                filtered_scene = scene_without_mesh_emitters(config.scene_xml, config.assets_root)
                if config.emitter_representation == "mesh":
                    emitter_mesh = restore_mesh_emitter(filtered_scene, config.checkpoint)
            if emitter_mesh is not None:
                sources.append(emitter_mesh)
        for path in sources:
            if Path(path).expanduser().resolve().is_relative_to(config.output_dir.resolve()):
                raise ValueError(f"Emitter input must be outside the output directory cleared at startup: {path}")
    config.output_dir = _recreate_output_dir(config.output_dir)
    if config.emitter_reconstruction_output is not None and config.emitter_representation == "mesh":
        target = config.output_dir / EMITTER_MESH
        target.parent.mkdir()
        if emitter_mesh is None:
            _extract_emitter_mesh(config, fixed.emitter_ply, target)
        else:
            shutil.copy2(emitter_mesh, target)
        print_status(f"Fixed emitter mesh     : {target}")
    if fixed is not None:
        config.scene_xml, config.pointcloud_ply = fixed.write(config.output_dir)
        if config.emitter_representation == "surfels":
            print_status(f"Fixed emitter surfels  : {fixed.emitter_count} from {fixed.emitter_ply}")
    elif filtered_scene is not None:
        config.scene_xml = str(config.output_dir / "scene.xml")
        filtered_scene.write(config.scene_xml, encoding="utf-8", xml_declaration=True)
        print_status(f"Saved scene XML        : {config.scene_xml}")
    else:
        _copy_scene_xml(config.scene_xml, config.output_dir)
    save_run_config(config.output_dir, config, run_name)


def print_run_configuration(
    config: OptimizationConfig,
    camera_ids: list[str],
    main_camera: str,
) -> None:
    renderer_settings = config.renderer_settings
    delayed = config.densification_delayed_refinement
    rows = (
        ("assets_root", config.assets_root),
        ("scene_xml", config.scene_xml),
        ("pointcloud", config.pointcloud_ply),
        ("dataset_path", config.dataset_path),
        ("target_color_space", f"{config.target_color_space} -> linear sRGB training"),
        ("surfel_bsdf", renderer_settings.surfel_bsdf),
        ("ggx_slab_shading_normal", renderer_settings.ggx_slab_shading_normal),
        ("shared_slab_lighting", renderer_settings.share_local_layer_direct_lighting),
        ("iterations", config.iterations),
        ("resume_iteration_offset", config.resume_iteration_offset),
        ("final_global_iteration", config.resume_iteration_offset + config.iterations),
        ("lr_base", config.learning_rate),
        ("lr_position", config.learning_rate_position),
        ("lr_rotation", config.learning_rate_rotation),
        ("lr_scale", config.learning_rate_scale),
        ("lr_color", config.learning_rate_albedo),
        ("lr_opacity", config.learning_rate_opacity),
        ("lr_beta", config.learning_rate_beta),
        ("lr_roughness", config.learning_rate_roughness),
        ("lr_metalness", config.learning_rate_metalness),
        ("lr_emission", config.learning_rate_emission),
        ("emitter_reconstruction", config.emitter_reconstruction),
        ("emitter_reconstruction_output", config.emitter_reconstruction_output),
        ("emitter_representation", config.emitter_representation if config.emitter_reconstruction_output else None),
        (
            "position_lr_decay",
            f"{config.use_position_lr_decay} "
            f"({config.position_lr_scale_init} -> {config.position_lr_scale_final})",
        ),
        ("lr_decay_timeline", f"start={config.lr_decay_start_iteration}, steps={config.lr_decay_max_steps}"),
        ("depth_distort_weight", config.depth_distort_weight),
        ("depth_distort_world_space", config.depth_distort_world_space),
        ("normal_consistency_mode", config.normal_consistency_mode),
        ("normal_from_depth_use_mean_depth", config.normal_from_depth_use_mean_depth),
        ("median_depth_retain_last_hit", renderer_settings.median_depth_retain_last_hit),
        ("surface_depth_use_slab_consensus", renderer_settings.surface_depth_use_slab_consensus),
        ("densification_interval", config.densification_interval),
        ("rebuild_bvh_interval", config.rebuild_bvh_interval),
        ("densification_image_space", config.densification_image_space),
        ("densification_abs_gradient", config.densification_abs_gradient),
        ("densification_score_coordinates", "normalized_image" if config.densification_image_space else "world"),
        ("densify_grad_abs_min", config.densification_grad_abs_min),
        ("densify_grad_abs_min_final", config.densification_grad_abs_min_final),
        ("densification_delayed_refinement", delayed),
        ("min_surfel_area", "scheduled" if delayed else config.min_surfel_area),
        ("densification_scale_min", "scheduled" if delayed else config.densification_scale_min),
        ("densification_split_method", config.densification_split_method),
        ("densification_ev_split_reduce_opacity", config.densification_ev_split_reduce_opacity),
        ("densification_use_cloning", config.densification_use_cloning),
        ("densification_clone_scale_fraction", "scheduled" if delayed else config.densification_clone_scale_fraction),
        ("densification_split_max_camera_share", config.densification_split_max_camera_share),
        ("densification_clone_second_view_ratio", config.densification_clone_second_view_ratio),
        ("densification_clone_second_view_start_iteration", config.densification_clone_second_view_start_iteration),
        (
            "densify_grad_abs_min_decay",
            f"{config.densification_grad_abs_min_decay_start_iteration} -> "
            f"{config.densification_grad_abs_min_decay_end_iteration}",
        ),
        ("prune_interval", config.prune_interval),
        ("mesh_extraction_interval", config.mesh_extraction_interval),
        ("mesh_min_free_vram_gib", config.mesh_min_free_vram_gib),
        ("mesh_vram_wait_seconds", config.mesh_vram_wait_seconds),
        ("mesh_oom_retries", config.mesh_oom_retries),
        ("mesh_extraction_depth_key", config.mesh_extraction_depth_key),
        ("mesh_export_learned_normals", config.mesh_export_learned_normals),
        ("save_final_mesh", config.save_final_mesh),
        ("geometry_gt", config.ground_truth),
        ("metrics_viewer", config.enable_metrics),
        ("image_preview", config.enable_image_preview),
        ("optimizer", config.optimizer_type),
        ("run_output_dir", config.output_dir),
        ("cameras", _format_camera_summary(camera_ids)),
        ("main camera", main_camera),
    )
    print_status("Starting optimization with configuration:")
    for label, value in rows:
        print_status(f"  {label:<27}: {value}")


def _start_companion(name: str, script: Path, arguments: list[str]) -> subprocess.Popen | None:
    if not script.is_file():
        print_status(f"Warning: {script.name} not found at {script}.")
        return None
    try:
        process = subprocess.Popen([sys.executable, str(script), *arguments])
    except Exception as exception:
        print_status(f"Warning: could not start {name} ({exception}). Continuing without it.")
        return None
    print_status(f"Started {name}: {script}")
    return process


def start_companions(config: OptimizationConfig) -> list[subprocess.Popen]:
    python_dir = Path(__file__).parent
    specifications = []
    if config.enable_image_preview:
        specifications.append((
            "image preview",
            python_dir / "image_preview.py",
            [
                "--output-path", str(config.output_dir.resolve()),
                "--refresh-ms", "200",
                "--parent-pid", str(os.getpid()),
            ],
        ))
    if config.enable_metrics:
        specifications.append((
            "metrics viewer",
            python_dir / "analyze" / "view_metrics_live.py",
            ["--run-dir", str(config.output_dir.resolve())],
        ))
    return [
        process
        for name, script, arguments in specifications
        if (process := _start_companion(name, script, arguments)) is not None
    ]


def stop_companions(processes: Iterable[subprocess.Popen]) -> None:
    for process in reversed(list(processes)):
        if process.poll() is not None:
            continue
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
