from __future__ import annotations

from pathlib import Path

import pale
from config import OptimizationConfig, parse_args
from render_hooks import get_training_camera_names
from run_setup import prepare_run, print_run_configuration, start_companions, stop_companions
from training import run_optimization
from viewer_session import ViewerSession, materialize_workspace, monitor_adjoint_kernels


def main(config: OptimizationConfig | None = None) -> None:
    """Train from config.py defaults, an optional --config YAML file and CLI overrides."""
    if config is None:
        config = parse_args()
    config.validate()
    renderer_settings = config.renderer_settings
    if not getattr(pale, "UNIFIED_SAMPLING", False):
        raise RuntimeError(f"Training requires the current pale build. Loaded {pale.__file__}. "
                           "Put the project's pale module directory first on PYTHONPATH.")
    session = ViewerSession(config.viewer_session, config.viewer_live_interval) if config.viewer_session else None
    try:
        if config.viewer_workspace:
            if session is None:
                raise ValueError("Viewer workspace initialization requires a viewer session")
            state = materialize_workspace(config.viewer_workspace, session.directory / "initial_scene.xml")
            config.scene_xml = str(session.directory / "initial_scene.xml")
            config.scene_xml_is_explicit = True
            config.pointcloud_ply = state["pointcloud"]
            config.pointcloud_ply_is_explicit = True
            config.assets_root = Path(state["asset_root"])
        if session and config.emitter_representation == "mesh":
            session.set_activity("Preparing fixed mesh emitter")
        prepare_run(config)

        if session:
            session.configure(config)
            session.set_activity("Initializing the training renderer")

        settings = renderer_settings.as_dict(config)
        if config.one_camera_per_iteration and getattr(pale, "SUPPORTS_SINGLE_CAMERA_BUFFERS", False):
            settings["single_camera_buffers"] = True
        renderer = pale.Renderer(
            str(config.assets_root),
            config.scene_xml,
            config.pointcloud_ply,
            settings,
        )

        camera_ids = get_training_camera_names(renderer)
        if len(camera_ids) == 0:
            raise RuntimeError("No cameras found in scene.")

        print_run_configuration(config, camera_ids, camera_ids[0])
        companions = start_companions(config)

        try:
            with monitor_adjoint_kernels(pale, session.directory if session else None):
                run_optimization(renderer, config, viewer_session=session)
        finally:
            stop_companions(companions)

    except BaseException as error:
        if session:
            session.finish(error)
        raise
    else:
        if session:
            session.finish()


if __name__ == "__main__":
    main()
