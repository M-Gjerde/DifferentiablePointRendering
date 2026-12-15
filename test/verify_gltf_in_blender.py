"""Run inside Blender; fixture is created by test_gltf_export.py."""
import math
from pathlib import Path
import sys

import bpy

path = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=str(path), export_import_convert_lighting_mode="SPEC")
scene = bpy.context.scene
lights = [obj for obj in scene.objects if obj.type == "LIGHT"]
assert len(lights) == 1 and lights[0].data.type == "POINT"
assert abs(lights[0].data.energy - 100) < 1e-4, lights[0].data.energy
assert (lights[0].location - __import__("mathutils").Vector((0, 0, 2))).length < 1e-5
meshes = [obj for obj in scene.objects if obj.type == "MESH"]
assert len(meshes) == 1 and len(meshes[0].data.uv_layers) == 1
material = meshes[0].data.materials[0]
assert any(node.type == "TEX_IMAGE" and node.image for node in material.node_tree.nodes)
principled = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
assert principled.inputs["Metallic"].default_value == 0
assert principled.inputs["Specular IOR Level"].default_value == 0
cameras = [obj for obj in scene.objects if obj.type == "CAMERA"]
assert len(cameras) == 1
scene.camera = cameras[0]
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 32
scene.render.resolution_x = scene.render.resolution_y = 64
scene.render.resolution_percentage = 100
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
# Blender gives newly imported lights a finite radius; use the ideal point limit
# for this analytic check of radiometry. This is not needed to import the scene.
lights[0].data.shadow_soft_size = 0
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.filepath = str(path.with_suffix(".exr"))
bpy.ops.render.render(write_still=True)
render = bpy.data.images.load(scene.render.filepath, check_existing=False)
index = (32 * 64 + 32) * 4
pixel = list(render.pixels[index:index + 3])
albedo = ((118 / 255 + .055) / 1.055)**2.4
expected = albedo * 100 / (4 * math.pi * 4) / math.pi
assert all(abs(value - expected) < expected * .08 for value in pixel), (pixel, expected)
print("BLENDER_GLTF_VERIFIED", pixel, "expected", expected)
