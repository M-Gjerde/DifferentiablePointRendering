"""Renderer subprocesses for compare_specular_orbit.py (each owns its runtime)."""
from __future__ import print_function
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np


def gaussian(method, work, job, repo, cloud):
    sys.path.insert(0, repo)
    import torch
    from gaussian_renderer import render, GaussianModel
    from utils.graphics_utils import getProjectionMatrix

    model = GaussianModel(3)  # all supplied baselines use degree-three SH
    model.load_ply(cloud)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=0)
    size = job["size"]
    fov = 2 * math.atan(size / (2 * job["focal"]))
    proj = getProjectionMatrix(0.01, 1000., fov, fov).T.cuda()
    bg = torch.zeros(3, device="cuda")
    options = dict(return_plane=False, return_depth_normal=False) if method == "pgsr" else {}
    with torch.no_grad():
        for i, position in enumerate(job["positions"]):
            forward = np.subtract(job["center"], position)
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0, 0, 1])
            right /= np.linalg.norm(right)
            c2w = np.eye(4)
            c2w[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
            c2w[:3, 3] = position
            view = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda").T.contiguous()
            camera = SimpleNamespace(FoVx=fov, FoVy=fov, image_width=size, image_height=size,
                                     world_view_transform=view, full_proj_transform=view @ proj,
                                     camera_center=torch.tensor(position, dtype=torch.float32, device="cuda"))
            rgb = render(camera, model, pipe, bg, **options)["render"].permute(1, 2, 0)
            np.save(work / method / ("%05d.npy" % i), rgb.cpu().numpy())


def pbdr(work, job):
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project / "python"))
    sys.path.append(str(project / "cmake-build-pybind"))
    import pale
    from config_checkpoint import saved_renderer_settings
    from run_config import find_run_config, load_run_config

    config_dir = Path(job["run"])
    if find_run_config(config_dir):
        settings = saved_renderer_settings(load_run_config(config_dir))
    else:
        # Standalone GGX PLY export. Use the local specular teapot render preset.
        settings = dict(integrator="path_tracing", surfel_bsdf="ggx", stable_ggx=True,
                        path_samples=64, path_bounces=3, path_roulette_start=3,
                        renderer_seed=137, max_local_surfel_hits=8, path_light_samples=1)
    if job.get("spp") is not None:
        settings["path_samples"] = job["spp"]
    source = Path(job["xml"])
    tree = ET.parse(str(source))
    root = tree.getroot()
    sensor, *others = root.findall("sensor")
    for other in others:
        root.remove(other)
    for node in root.findall(".//string[@name='filename']"):
        node.set("value", str((source.parent / node.get("value")).resolve()))
    size = job["size"]
    for key, value in dict(fx=job["focal"], fy=job["focal"], cx=(size-1)/2, cy=(size-1)/2,
                           near_clip=.01, far_clip=1000).items():
        sensor.find("float[@name='%s']" % key).set("value", str(value))
    for node in sensor.findall("film/integer"):
        if node.get("name") in ("width", "height"):
            node.set("value", str(size))
    camera = sensor.get("id")
    look = sensor.find("transform/lookat")
    look.set("up", "0,0,1")
    look.set("target", ",".join(map(str, job["center"])))
    xml = work / "orbit-camera.xml"
    for i, position in enumerate(job["positions"]):
        look.set("origin", ",".join(map(str, position)))
        tree.write(str(xml))
        renderer = pale.Renderer(str(project / "Assets"), str(xml), job["points"], settings)
        pixels = renderer.render_forward(camera)[camera]["raw"]
        np.save(work / "pbdr" / ("%05d.npy" % i), np.asarray(pixels)[..., :3])
        del pixels, renderer


def blender(work, job):
    import bpy
    from mathutils import Vector
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_display import save_display

    scene = bpy.context.scene
    capture = job["capture"]
    scene.frame_set(capture["frame"])
    render = capture["render"]
    scene.render.engine = "CYCLES"
    scene.cycles.samples = render["samples"]
    scene.cycles.max_bounces = render["max_bounces"]
    scene.cycles.use_denoising = render["denoising"]
    scene.cycles.use_adaptive_sampling = render["adaptive_sampling"]
    scene.world = bpy.data.worlds.new("Black capture world")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0
    scene.render.film_transparent = False
    scene.render.use_sequencer = False
    scene.render.use_compositing = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.gamma = 1.
    scene.view_settings.exposure = job["ev"]
    scene.display_settings.display_device = "sRGB"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.color_management = "FOLLOW_SCENE"
    size = job["size"]
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    data = bpy.data.cameras.new("Orbit")
    data.sensor_fit = "HORIZONTAL"
    data.lens = job["focal"] * data.sensor_width / size
    data.clip_start, data.clip_end = .01, 1000
    camera = bpy.data.objects.new("Orbit", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    for i, position in enumerate(job["positions"]):
        camera.location = position
        camera.rotation_euler = (Vector(job["center"])-camera.location).to_track_quat("-Z", "Y").to_euler()
        name = "%05d" % i
        scene.render.filepath = str(work / "blender" / (name + ".png"))
        bpy.ops.render.render(write_still=True)
        for method in ("2dgs", "pgsr", "pbdr"):
            prefix = work / method / name
            save_display(scene, prefix.with_suffix(".npy"), prefix.with_suffix(".png"), 1.)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else sys.argv[1:]
    method, directory = argv[:2]
    work = Path(directory).resolve()
    job = json.loads((work / "job.json").read_text())
    if method == "pbdr":
        pbdr(work, job)
    elif method == "blender":
        blender(work, job)
    else:
        gaussian(method, work, job, *argv[2:])
