"""Export reconstructed reflectance and beta-surfel area lights as a self-contained glTF 2.0 GLB.

The textures sample optimized surfel material parameters at UV texel positions.
Transferring a surfel field to a triangle surface is an approximation;
the bake reports texels for which no nearby surfel footprint covers the surface.
"""
from __future__ import annotations

import json
import math
import os
import struct
import threading
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from tqdm import tqdm


Z_UP_TO_Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
# Match the native surfel defaults and roughness floor in OptimizationConstraints.h.
SURFEL_MATERIAL_DEFAULTS = {"roughness": 0.5, "metalness": 0.0}
MINIMUM_GGX_ROUGHNESS = 0.01


def resolve_uv_parallelism(triangle_count: int, partitions: int = 0, threads: int = 0) -> tuple[int, int]:
    """Keep unwrap tasks bounded in size; cap automatic CPU concurrency at eight.

    More partitions introduce more UV islands, but do not simplify the geometry.
    Explicit partitions=1 restores Open3D's original single-partition behavior.
    """
    if partitions < 0 or threads < 0:
        raise ValueError("UV partitions and threads must be non-negative (0 means automatic)")
    if partitions == 0:
        partitions = min(32, max(1, math.ceil(triangle_count / 100_000)))
    if threads == 0:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        threads = min(8, available)
    return partitions, min(threads, partitions)


def compute_uvatlas_with_elapsed_progress(
        tensor_mesh,
        *,
        texture_size: int,
        partitions: int,
        threads: int,
) -> tuple[float, int, int]:
    """Run Open3D's opaque unwrap call with an elapsed-time indicator."""
    result: dict[str, tuple[float, int, int]] = {}
    error: dict[str, BaseException] = {}
    completed = threading.Event()

    def unwrap() -> None:
        try:
            result["value"] = tensor_mesh.compute_uvatlas(
                size=texture_size,
                gutter=4.0,
                parallel_partitions=partitions,
                nthreads=threads,
            )
        except BaseException as exception:
            error["value"] = exception
        finally:
            completed.set()

    worker = threading.Thread(target=unwrap, name="uv-atlas", daemon=False)
    worker.start()
    with tqdm(
            desc="Unwrapping UV atlas",
            unit="s",
            dynamic_ncols=True,
            bar_format="{desc}: {elapsed} elapsed",
    ) as progress:
        while not completed.wait(timeout=1.0):
            progress.update(1)
    worker.join()

    if "value" in error:
        raise error["value"]
    return result["value"]


def linear_to_srgb8(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    encoded = np.where(linear <= 0.0031308, 12.92 * linear,
                       1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    return np.rint(encoded * 255.0).astype(np.uint8)


def validate_parameters(parameters: dict) -> dict[str, np.ndarray]:
    result = {}
    count = len(parameters["position"])
    for name, width in (("position", 3), ("rotation", 4), ("scale", 2),
                        ("albedo", 3), ("opacity", 1), ("beta", 1), ("power", 1)):
        value = np.asarray(parameters[name], dtype=np.float64)
        if width == 1:
            value = value.reshape(-1)
        expected = (count,) if width == 1 else (count, width)
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError(f"Invalid surfel {name}: expected finite {expected} values")
        result[name] = value
    if np.any(result["power"] < 0):
        raise ValueError("Light power must be non-negative")
    if np.any((result["albedo"] < 0) | (result["albedo"] > 1)):
        raise ValueError("Reconstructed albedos must be linear RGB in [0, 1]")
    if np.any((result["opacity"] < 0) | (result["opacity"] > 1)):
        raise ValueError("Surfel opacity must be in [0, 1]")
    if "emission" in parameters:
        emission = np.asarray(parameters["emission"], dtype=float)
        if emission.shape != (count, 3) or not np.all(np.isfinite(emission) & (emission >= 0)):
            raise ValueError("Expected three nonnegative spectral amplitudes per surfel")
        result["emission"] = emission
        result["power"] = np.where(np.any(emission > 0, axis=1), 1., result["power"])
    for name in SURFEL_MATERIAL_DEFAULTS:
        if name in parameters:
            value = np.asarray(parameters[name], dtype=np.float64).reshape(-1)
            if value.shape != (count,) or not np.all((value >= 0) & (value <= 1)):
                raise ValueError(f"Expected {count} surfel {name} values in [0, 1]")
            result[name] = value
    return result


def load_surfel_parameters(points_path: Path) -> dict[str, np.ndarray]:
    """Read the named reflectance/light fields from PALE's ASCII checkpoint PLY."""
    properties = []
    count = None
    element = None
    with Path(points_path).open("r", encoding="ascii") as stream:
        if stream.readline().strip() != "ply":
            raise ValueError("Expected a PLY checkpoint")
        if stream.readline().strip() != "format ascii 1.0":
            raise ValueError("Expected a PALE ASCII PLY checkpoint")
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "end_header":
                break
            if fields[0] == "element":
                element = fields[1]
                if element == "vertex":
                    count = int(fields[2])
            if fields[0] == "property" and element == "vertex":
                if fields[1] == "list":
                    raise ValueError("List-valued vertex properties are not supported")
                properties.append(fields[-1])
        else:
            raise ValueError("Missing PLY end_header")
        if count is None or count <= 0:
            raise ValueError("Checkpoint contains no vertices")
        values = np.loadtxt(stream, max_rows=count, ndmin=2)
    if values.shape != (count, len(properties)):
        raise ValueError("Checkpoint vertex data does not match its header")
    mapping = {"position": ["x", "y", "z"], "rotation": ["rot_w", "rot_x", "rot_y", "rot_z"],
               "scale": ["su", "sv"], "albedo": ["albedo_r", "albedo_g", "albedo_b"],
               "opacity": ["opacity"], "beta": ["beta"], "power": ["power"]}
    emission_names = ["emission_r", "emission_g", "emission_b"]
    if any(field in properties for field in emission_names):
        mapping["emission"] = emission_names
        if "power" not in properties:
            del mapping["power"]
    mapping.update({name: [name] for name in SURFEL_MATERIAL_DEFAULTS if name in properties})
    result = {name: values[:, [properties.index(field) for field in fields]]
              for name, fields in mapping.items()}
    if "power" not in result:
        result["power"] = np.any(result["emission"] > 0, axis=1).astype(float)
    return validate_parameters(result)


class SurfelMaterialSampler:
    """Transfer local reflectance, with plane/normal checks to reduce bleeding.

    Nearest-center candidates are blended by their beta footprints, opacity and
    distance to their planes. Uncovered texels use the closest compatible surfel
    and are counted explicitly. Neither lighting nor view colors are inputs.
    """

    def __init__(self, parameters: dict, neighbors: int = 32, *, ggx: bool = False):
        p = validate_parameters(parameters)
        keep = (p["power"] == 0) & (p["opacity"] > 0)
        if not keep.any():
            raise ValueError("No non-emissive, non-transparent surfels to bake")
        self.p = {name: value[keep] for name, value in p.items()}
        if np.any(self.p["scale"] <= 0):
            raise ValueError("Surface surfel scales must be positive")
        q = self.p["rotation"]
        lengths = np.linalg.norm(q, axis=1, keepdims=True)
        if np.any(lengths < 1e-12):
            raise ValueError("Surface surfel rotations must be nonzero quaternions")
        w, x, y, z = (q / lengths).T
        self.u = np.column_stack((1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)))
        self.v = np.column_stack((2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x)))
        self.n = np.cross(self.u, self.v)
        self.tree = cKDTree(self.p["position"])
        self.neighbors = min(max(1, neighbors), len(self.p["position"]))
        self.values = self.p["albedo"]
        if ggx:
            count = len(self.values)
            roughness = self.p.get("roughness")
            metalness = self.p.get("metalness")
            if roughness is None:
                roughness = np.full(count, SURFEL_MATERIAL_DEFAULTS["roughness"])
            if metalness is None:
                metalness = np.full(count, SURFEL_MATERIAL_DEFAULTS["metalness"])
            self.values = np.column_stack((self.values, np.maximum(roughness, MINIMUM_GGX_ROUGHNESS), metalness))
        self.fallback_count = 0
        self.sample_count = 0

    def sample(self, positions: np.ndarray, normals: np.ndarray, *, progress: bool = False) -> np.ndarray:
        output = np.empty((len(positions), self.values.shape[1]), dtype=np.float32)
        started = last_report = time.perf_counter()
        for start in range(0, len(positions), 16384):
            end = min(start + 16384, len(positions))
            distance, ids = self.tree.query(positions[start:end], k=self.neighbors, workers=1)
            distance = distance.reshape(end - start, self.neighbors)
            ids = ids.reshape(end - start, self.neighbors)
            delta = positions[start:end, None, :] - self.p["position"][ids]
            u = np.sum(delta * self.u[ids], axis=-1) / self.p["scale"][ids, 0]
            v = np.sum(delta * self.v[ids], axis=-1) / self.p["scale"][ids, 1]
            plane_distance = np.sum(delta * self.n[ids], axis=-1)
            alignment = np.abs(np.sum(normals[start:end, None, :] * self.n[ids], axis=-1))
            # A narrow normal-distance band discourages transfer across thin walls.
            band = np.maximum(self.p["scale"][ids].min(axis=-1) * 0.1, 1e-8)
            base = np.maximum(1.0 - u*u - v*v, 0.0)
            exponent = 4.0 * np.exp(np.clip(self.p["beta"][ids], -80, 12))
            weights = (np.power(base, exponent) * self.p["opacity"][ids]
                       * alignment**4 * np.exp(-0.5 * (plane_distance / band)**2))
            weights[(base <= 0) | (alignment < 0.5)] = 0
            totals = weights.sum(axis=1)
            covered = totals > 1e-12
            material = np.sum(weights[..., None] * self.values[ids], axis=1)
            material[covered] /= totals[covered, None]
            # Penalize incompatible normals without requiring consistently oriented
            # surfels: PALE can shade either side of a surfel.
            score = distance / np.maximum(alignment, 0.05)**2
            nearest = ids[np.arange(len(ids)), np.argmin(score, axis=1)]
            material[~covered] = self.values[nearest[~covered]]
            output[start:end] = material
            self.fallback_count += int((~covered).sum())
            self.sample_count += end - start
            now = time.perf_counter()
            if progress and (now - last_report >= 5 or end == len(positions)):
                print(f"Material sampling: {end:,}/{len(positions):,} texels "
                      f"({end / len(positions):.0%}), {now - started:.1f}s", flush=True)
                last_report = now
        return output


def transfer_surfel_normals(mesh, parameters: dict, voxel_size: float) -> dict:
    """Blend disk orientations onto the cleaned mesh without moving any geometry.

    The support of an anisotropic disk can extend well beyond the nearest
    centers. Query vertices inside each disk's bounding sphere, then test its
    actual elliptical footprint. Distances perpendicular to it use TSDF units.
    """
    import open3d as o3d

    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("Learned normals require a positive finite TSDF voxel size")
    field = SurfelMaterialSampler(parameters)
    p = field.p
    positions = np.asarray(mesh.vertices)
    mesh.compute_vertex_normals()
    geometric = np.asarray(mesh.vertex_normals)
    sigma, band, prior = 1.5, 4.0, 0.125
    result = prior * geometric
    tree = cKDTree(positions)
    radii = np.hypot(p["scale"].max(axis=1), band * voxel_size)
    exponents = 4.0 * np.exp(np.clip(p["beta"], -80, 12))
    supported = np.zeros(len(positions), dtype=bool)
    # Bound temporary storage even for large disks and dense room meshes.
    for start in range(0, len(radii), 32):
        batch = slice(start, start + 32)
        neighbors = tree.query_ball_point(p["position"][batch], radii[batch], return_sorted=False)
        for i, ids in enumerate(neighbors, start):
            for offset in range(0, len(ids), 65536):
                vertex = np.asarray(ids[offset:offset + 65536], dtype=np.intp)
                delta = positions[vertex] - p["position"][i]
                u = delta @ field.u[i] / p["scale"][i, 0]
                v = delta @ field.v[i] / p["scale"][i, 1]
                h = (delta @ field.n[i]) / voxel_size
                base = 1.0 - u*u - v*v
                keep = (base > 0) & (np.abs(h) <= band)
                vertex = vertex[keep]
                if not len(vertex):
                    continue
                alignment = geometric[vertex] @ field.n[i]
                alpha = p["opacity"][i] * base[keep] ** exponents[i]
                weight = alpha * np.exp(-0.5 * (h[keep] / sigma)**2) * alignment**2
                result[vertex] += (weight * np.sign(alignment))[:, None] * field.n[i]
                supported[vertex] |= weight > 0
    lengths = np.linalg.norm(result, axis=1)
    if not np.isfinite(lengths).all():
        raise ValueError("Non-finite learned mesh normals")
    valid = lengths > 1e-14
    result /= np.where(valid, lengths, 1.)[:, None]
    # Opposite TSDF slivers can cancel exactly, leaving no orientation for
    # alignment. Reuse an effectively coincident normal without welding the
    # vertices. If isolated, use the nearest active disk's own orientation.
    missing = np.flatnonzero(~valid)
    for i in missing:
        ids = np.asarray(tree.query_ball_point(positions[i], voxel_size * 1e-4), dtype=np.intp)
        ids = ids[valid[ids]]
        if len(ids):
            nearest = ids[np.argmin(np.linalg.norm(positions[ids] - positions[i], axis=1))]
            result[i] = result[nearest]
        else:
            _, nearest = field.tree.query(positions[i])
            result[i] = field.n[nearest]
    mesh.vertex_normals = o3d.utility.Vector3dVector(result)
    return {"source": "learned_surfels", "sigma_voxels": sigma, "band_voxels": band,
            "mesh_prior": prior, "supported_vertices": int(supported.sum()), "vertices": len(positions),
            "degenerate_normal_fallbacks": len(missing)}


def split_disconnected_vertex_fans(mesh) -> int:
    """Separate pinched TSDF vertices without moving or removing any triangles."""
    import open3d as o3d

    bad_vertices = np.asarray(mesh.get_non_manifold_vertices(), dtype=np.int64)
    if not len(bad_vertices):
        return 0
    triangles = np.asarray(mesh.triangles).copy()
    vertices = np.asarray(mesh.vertices)
    original_count = len(vertices)
    extra_vertices = []
    # Index incident faces once. Scanning the entire multi-million-face mesh for
    # each pinched vertex made topology preparation quadratic in practice.
    incident_faces = {int(vertex): [] for vertex in bad_vertices}
    rows, columns = np.nonzero(np.isin(triangles, bad_vertices))
    for face, vertex in zip(rows, triangles[rows, columns]):
        incident_faces[int(vertex)].append(int(face))
    for vertex in bad_vertices:
        incident = incident_faces[int(vertex)]
        edge_faces = {}
        for face in incident:
            for neighbor in triangles[face]:
                if neighbor != vertex:
                    edge_faces.setdefault(int(neighbor), []).append(int(face))
        adjacency = {int(face): set() for face in incident}
        for faces in edge_faces.values():
            if len(faces) == 2:
                a, b = faces
                adjacency[a].add(b)
                adjacency[b].add(a)
        remaining = set(adjacency)
        first = True
        while remaining:
            pending = [min(remaining)]
            component = []
            while pending:
                face = pending.pop()
                if face not in remaining:
                    continue
                remaining.remove(face)
                component.append(face)
                pending.extend(adjacency[face] & remaining)
            if first:
                first = False
                continue
            new_vertex = original_count + len(extra_vertices)
            extra_vertices.append(vertex)
            for face in component:
                triangles[face, triangles[face] == vertex] = new_vertex
    if extra_vertices:
        # A UV split must duplicate the shading normal along with its position.
        if mesh.has_vertex_normals():
            normals = np.asarray(mesh.vertex_normals)
            mesh.vertex_normals = o3d.utility.Vector3dVector(np.vstack((normals, normals[extra_vertices])))
        mesh.vertices = o3d.utility.Vector3dVector(np.vstack((vertices, vertices[extra_vertices])))
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    return len(extra_vertices)


def repair_non_manifold_edges(mesh) -> tuple[int, int]:
    """Remove the smallest set of incident triangles needed for edge manifoldness."""
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    non_manifold_edge_count = len(mesh.get_non_manifold_edges(allow_boundary_edges=True))
    if non_manifold_edge_count == 0:
        return 0, 0

    triangle_count_before = len(mesh.triangles)
    mesh.remove_non_manifold_edges()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    return non_manifold_edge_count, triangle_count_before - len(mesh.triangles)


def bake_material_atlas(mesh, parameters: dict, texture_size: int = 2048,
                        *, ggx: bool = False, uv_partitions: int = 0, uv_threads: int = 0,
                        preserve_vertex_normals: bool = False):
    """Return a UV-mapped mesh, albedo, optional metallic-roughness map and diagnostics."""
    import open3d as o3d

    if texture_size < 32 or texture_size > 16384:
        raise ValueError("Texture size must be between 32 and 16384 pixels")
    if len(mesh.triangles) == 0 or not np.isfinite(np.asarray(mesh.vertices)).all():
        raise ValueError("Cannot export empty or non-finite mesh geometry")
    partitions, threads = resolve_uv_parallelism(len(mesh.triangles), uv_partitions, uv_threads)
    preparation_started = time.perf_counter()
    print(f"Preparing {len(mesh.triangles):,} triangles for UV export", flush=True)
    # Work on a copy: preserve the mesh used for geometry metrics / PLY output.
    mesh = o3d.geometry.TriangleMesh(mesh)
    non_manifold_edges, removed_triangles = repair_non_manifold_edges(mesh)
    if len(mesh.triangles) == 0:
        raise ValueError("No non-degenerate triangles to export")
    if non_manifold_edges:
        print(
            f"UV repair: removed {removed_triangles:,} triangles across "
            f"{non_manifold_edges:,} non-manifold edges.",
            flush=True,
        )
    if not mesh.is_edge_manifold(allow_boundary_edges=True):
        raise ValueError("UV unwrapping requires manifold edges; repair the extracted mesh first")
    split_vertices = split_disconnected_vertex_fans(mesh)
    if not mesh.is_vertex_manifold():
        raise ValueError("UV unwrapping requires manifold vertices; repair the extracted mesh first")
    # Keep geometric normals for the material lookup so a shading-only change
    # cannot change albedo, roughness or metalness at a given texel.
    shading_normals = None
    if preserve_vertex_normals:
        if not mesh.has_vertex_normals():
            raise ValueError("Missing shading normals after mesh preparation")
        shading_normals = np.array(mesh.vertex_normals, dtype=np.float32)
    mesh.compute_vertex_normals()
    tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    preparation_seconds = time.perf_counter() - preparation_started
    print(f"Mesh preparation finished in {preparation_seconds:.1f}s "
          f"({split_vertices:,} pinched vertices split)", flush=True)
    print(f"Unwrapping {len(mesh.triangles):,} triangles for a {texture_size}px material atlas "
          f"on CPU: {partitions} requested partitions, {threads} threads. "
          "Showing elapsed time; Open3D does not report completion progress.", flush=True)
    unwrap_started = time.perf_counter()
    stretch, charts, actual_partitions = compute_uvatlas_with_elapsed_progress(
        tensor_mesh,
        texture_size=texture_size,
        partitions=partitions,
        threads=threads,
    )
    unwrap_seconds = time.perf_counter() - unwrap_started
    print(f"UV unwrap finished in {unwrap_seconds:.1f}s: {charts:,} charts, "
          f"{actual_partitions} partitions. Baking texel positions and normals...", flush=True)
    raster_started = time.perf_counter()
    # Bake surface positions, not vertex colors. This allows texture detail finer
    # than the mesh tessellation. NaN marks unused atlas pixels, including origin.
    maps = tensor_mesh.bake_vertex_attr_textures(
        texture_size, {"positions", "normals"}, margin=2.0,
        fill=float("nan"), update_material=False,
    )
    positions = maps["positions"].numpy()
    normals = maps["normals"].numpy()
    valid = np.isfinite(positions).all(axis=-1) & np.isfinite(normals).all(axis=-1)
    if not valid.any():
        raise ValueError("UV atlas contains no covered texels")
    raster_seconds = time.perf_counter() - raster_started
    print(f"Texel geometry baked in {raster_seconds:.1f}s. "
          f"Sampling {int(valid.sum()):,} texels from optimized surfel materials...", flush=True)
    sampled_normals = normals[valid]
    sampled_normals /= np.maximum(np.linalg.norm(sampled_normals, axis=-1, keepdims=True), 1e-12)
    sampler = SurfelMaterialSampler(parameters, ggx=ggx)
    sampling_started = time.perf_counter()
    samples = sampler.sample(positions[valid], sampled_normals, progress=True)
    albedo = np.zeros((texture_size, texture_size, 3), dtype=np.uint8)
    albedo[valid] = linear_to_srgb8(samples[:, :3])
    metallic_roughness = None
    if ggx:
        metallic_roughness = np.zeros_like(albedo)
        # glTF stores linear roughness in green and linear metalness in blue.
        metallic_roughness[valid, 1:] = np.rint(np.clip(samples[:, 3:], 0.0, 1.0) * 255).astype(np.uint8)
    diagnostics = {"texture_size": texture_size, "uv_charts": int(charts),
                   "uv_partitions": int(actual_partitions), "uv_threads": threads,
                   "preparation_seconds": preparation_seconds, "unwrap_seconds": unwrap_seconds,
                   "texel_geometry_seconds": raster_seconds,
                   "albedo_sampling_seconds": time.perf_counter() - sampling_started,
                   "split_pinched_vertices": split_vertices,
                   "uv_stretch": float(stretch), "sampled_texels": sampler.sample_count,
                   "fallback_texels": sampler.fallback_count,
                   "albedo_source": "optimized_surfel_albedo",
                   "transfer": "local_beta_footprint_with_plane_and_normal_weights"}
    if sampler.fallback_count:
        warnings.warn(f"Material transfer used nearest-surface fallback for "
                      f"{sampler.fallback_count / sampler.sample_count:.1%} of atlas samples")
    if shading_normals is not None:
        tensor_mesh.vertex.normals = o3d.core.Tensor(shading_normals)
    return tensor_mesh, albedo, metallic_roughness, diagnostics


class GlbBuilder:
    def __init__(self):
        self.binary = bytearray()
        self.document = {"asset": {"version": "2.0", "generator": "PALE reconstruction exporter"},
                         "scene": 0, "scenes": [{"nodes": []}], "nodes": [],
                         "bufferViews": [], "accessors": []}

    def buffer_view(self, data: bytes, target: int | None = None) -> int:
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        view = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.binary.extend(data)
        self.document["bufferViews"].append(view)
        return len(self.document["bufferViews"]) - 1

    def accessor(self, values: np.ndarray, kind: str, indices: bool = False) -> int:
        values = np.asarray(values, dtype="<u4" if indices else "<f4")
        entry = {"bufferView": self.buffer_view(values.tobytes(), 34963 if indices else 34962),
                 "componentType": 5125 if indices else 5126, "count": len(values), "type": kind}
        if kind == "VEC3":
            entry.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        self.document["accessors"].append(entry)
        return len(self.document["accessors"]) - 1

    def node(self, value: dict):
        self.document["scenes"][0]["nodes"].append(len(self.document["nodes"]))
        self.document["nodes"].append(value)

    def write(self, path: Path):
        self.document["buffers"] = [{"byteLength": len(self.binary)}]
        encoded = json.dumps(self.document, allow_nan=False, separators=(",", ":")).encode("utf-8")
        encoded += b" " * (-len(encoded) % 4)
        binary = bytes(self.binary) + b"\0" * (-len(self.binary) % 4)
        total_length = 12 + 8 + len(encoded) + 8 + len(binary)
        with path.open("wb") as stream:
            stream.write(struct.pack("<4sII", b"glTF", 2, total_length))
            stream.write(struct.pack("<I4s", len(encoded), b"JSON"))
            stream.write(encoded)
            stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
            stream.write(binary)


def append_beta_emitter(builder, p, index, meters_per_unit, response):
    """Tessellate the ellipse and interpolate beta coverage with vertex alpha."""
    from scipy.spatial.transform import Rotation

    radii = p["scale"][index].copy()
    center = p["position"][index]
    quat = p["rotation"][index].copy()
    opacity = float(p["opacity"][index])
    exponent = 4 * math.exp(float(p["beta"][index]))
    if "emission" in p:
        amplitudes = p["emission"][index]
    else:
        if np.any(radii <= 0):
            receivers = p["position"][p["power"] == 0]
            target = (receivers.min(0) + receivers.max(0))/2 if receivers.size else np.zeros(3)
            direction = target - center
            distance = np.linalg.norm(direction)
            radii[:] = .01 * (distance or 1.)
            opacity = 1.
            if np.linalg.norm(quat) < 1e-10 and distance > 0:
                n = direction / distance
                quat = np.array([1+n[2], -n[1], n[0], 0]) if n[2] > -.999999 else np.array([0,1,0,0])
        amplitudes = p["albedo"][index] * p["power"][index] * (1+exponent) / (math.pi**2 * radii.prod())
    if np.any(radii <= 0):
        raise ValueError(f"Emitter {index} needs positive radii")

    rotation = Rotation.from_quat(quat[[1,2,3,0]]) if np.linalg.norm(quat) > 1e-10 else Rotation.identity()
    # Contours concentrate vertices in narrow lobes. Include the support boundary.
    rings = 20
    segments = 48
    r = np.linspace(0, 1, rings+1)
    if exponent >= 1:
        r[1:-1] = np.sqrt(-np.expm1(np.log1p(-r[1:-1]) / exponent))
    angles = 2*np.pi*np.arange(segments)/segments
    circle = np.column_stack((radii[0]*np.cos(angles), radii[1]*np.sin(angles), np.zeros(segments)))
    vertices = np.vstack((np.zeros((1,3)), (r[1:,None,None]*circle).reshape(-1,3)))
    positions = (rotation.apply(vertices) + center) @ Z_UP_TO_Y_UP.T * meters_per_unit
    colors = np.ones((len(vertices), 4))
    colors[:, 3] = opacity * np.r_[1, np.repeat((1-r[1:]**2)**exponent, segments)]
    triangles = []
    for j in range(segments):
        a, b = 1+j, 1+(j+1)%segments
        triangles.append((0, a, b))
        for ring in range(1, rings):
            triangles.extend(((a,a+segments,b+segments), (a,b+segments,b)))
            a, b = a+segments, b+segments

    rgb = response @ amplitudes
    strength = max(1., float(rgb.max()))
    name = f"Beta emitter {index}"
    doc = builder.document
    material = len(doc["materials"])
    doc["materials"].append({"name": name, "alphaMode": "BLEND", "doubleSided": False,
        "pbrMetallicRoughness": {"baseColorFactor": [0,0,0,1], "metallicFactor": 0, "roughnessFactor": 1},
        "emissiveFactor": (rgb/strength).tolist(),
        "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}})
    mesh = len(doc["meshes"])
    doc["meshes"].append({"name": name, "primitives": [{
        "attributes": {"POSITION": builder.accessor(positions, "VEC3"), "COLOR_0": builder.accessor(colors, "VEC4")},
        "indices": builder.accessor(np.asarray(triangles).ravel(), "SCALAR", indices=True), "material": material}]})
    builder.node({"name": name, "mesh": mesh, "extras": {"pale_surfel_index": int(index),
        "emission_amplitudes": amplitudes.tolist(), "opacity": opacity, "beta": float(p["beta"][index])}})


def export_reconstruction_glb(mesh, parameters: dict, output_path: Path,
                              *, surfel_bsdf: str = "ggx", cameras=(), texture_size: int = 2048,
                              meters_per_unit: float = 1.0,
                              uv_partitions: int = 0, uv_threads: int = 0,
                              include_lights: bool = True, emitter_response_matrix=None,
                              preserve_vertex_normals: bool = False) -> Path:
    """Export a textured Lambertian or metallic-roughness material and optional scene nodes.

    Input coordinates use PALE's Z-up convention. Cameras use OpenCV extrinsics.
    Emitter meshes carry linear RGB radiance and the original spectral amplitudes.
    """
    import io

    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("meters_per_unit must be positive and finite")
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".glb":
        raise ValueError("Output must have a .glb extension")
    if surfel_bsdf not in ("lambertian", "ggx"):
        raise ValueError("surfel_bsdf must be 'lambertian' or 'ggx'")
    parameters = validate_parameters(parameters)
    tensor_mesh, albedo, metallic_roughness, diagnostics = bake_material_atlas(
        mesh, parameters, texture_size, ggx=surfel_bsdf == "ggx",
        uv_partitions=uv_partitions, uv_threads=uv_threads, preserve_vertex_normals=preserve_vertex_normals,
    )
    print("Packing textured mesh, lights and cameras into GLB...", flush=True)
    positions = tensor_mesh.vertex.positions.numpy()
    normals = tensor_mesh.vertex.normals.numpy()
    triangles = tensor_mesh.triangle.indices.numpy()
    uvs = tensor_mesh.triangle.texture_uvs.numpy().reshape(-1, 2).copy()
    # Open3D's atlas uses bottom-left UVs; glTF uses top-left texture coordinates.
    uvs[:, 1] = 1.0 - uvs[:, 1]
    # Split only at UV seams, preserving smooth normals across those seams.
    corners = np.column_stack((triangles.reshape(-1), uvs))
    unique, inverse = np.unique(corners, axis=0, return_inverse=True)
    vertex_ids = unique[:, 0].astype(np.int64)
    positions = (positions[vertex_ids] @ Z_UP_TO_Y_UP.T) * meters_per_unit
    normals = normals[vertex_ids] @ Z_UP_TO_Y_UP.T
    builder = GlbBuilder()
    attributes = {"POSITION": builder.accessor(positions, "VEC3"),
                  "NORMAL": builder.accessor(normals, "VEC3"),
                  "TEXCOORD_0": builder.accessor(unique[:, 1:], "VEC2")}
    indices = builder.accessor(inverse, "SCALAR", indices=True)
    doc = builder.document
    maps = [("albedo", "Reconstructed albedo", albedo)]
    if metallic_roughness is not None:
        maps.append(("metallic_roughness", "Reconstructed metallic-roughness", metallic_roughness))
    doc["images"] = []
    doc["samplers"] = [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}]
    doc["textures"] = []
    pngs = {}
    for suffix, name, image in maps:
        png = io.BytesIO()
        Image.fromarray(image).save(png, format="PNG")
        pngs[suffix] = png.getvalue()
        doc["textures"].append({"source": len(doc["images"]), "sampler": 0})
        doc["images"].append({"name": name, "mimeType": "image/png", "bufferView": builder.buffer_view(pngs[suffix])})
    pbr = {"baseColorFactor": [1, 1, 1, 1], "baseColorTexture": {"index": 0, "texCoord": 0},
           "metallicFactor": 0, "roughnessFactor": 1}
    material = {"name": "Reconstructed Lambertian albedo", "doubleSided": True, "pbrMetallicRoughness": pbr}
    if metallic_roughness is not None:
        material["name"] = "Reconstructed GGX material"
        pbr.update(metallicFactor=1, metallicRoughnessTexture={"index": 1, "texCoord": 0})
    else:
        material["extensions"] = {"KHR_materials_specular": {"specularFactor": 0}}
        doc["extensionsUsed"] = ["KHR_materials_specular"]
        doc["extensionsRequired"] = ["KHR_materials_specular"]
    doc["materials"] = [material]
    doc["meshes"] = [{"name": "Reconstruction", "primitives": [
        {"attributes": attributes, "indices": indices, "material": 0, "mode": 4}]}]
    builder.node({"name": "Reconstruction", "mesh": 0})

    lights = np.flatnonzero(parameters["power"] > 0) if include_lights else []
    if len(lights):
        if emitter_response_matrix is None:
            from pale import default_emitter_response
            emitter_response_matrix = default_emitter_response()
        response = np.asarray(emitter_response_matrix, dtype=float)
        if response.shape != (3,3) or not np.all(np.isfinite(response) & (response >= 0)):
            raise ValueError("Invalid emitter response matrix")
        for index in lights:
            append_beta_emitter(builder, parameters, index, meters_per_unit, response)
        doc.setdefault("extensionsUsed", []).append("KHR_materials_emissive_strength")

    omitted_cameras = []
    for camera in cameras:
        # Core glTF cannot express shifted principal points or arbitrary fx/fy.
        if (not np.isclose(camera.fx, camera.fy, rtol=1e-5)
                or abs(camera.cx - camera.width / 2) > 0.5
                or abs(camera.cy - camera.height / 2) > 0.5):
            omitted_cameras.append(camera.name)
            warnings.warn(f"Skipping camera {camera.name}: asymmetric intrinsics are not supported by core glTF")
            continue
        if min(camera.width, camera.height, camera.fx, camera.fy) <= 0:
            raise ValueError(f"Invalid camera intrinsics: {camera.name}")
        transform = np.linalg.inv(camera.world_to_camera) @ np.diag([1, -1, -1, 1])
        transform[:3, :3] = Z_UP_TO_Y_UP @ transform[:3, :3]
        transform[:3, 3] = Z_UP_TO_Y_UP @ transform[:3, 3] * meters_per_unit
        camera_id = len(doc.setdefault("cameras", []))
        doc["cameras"].append({"name": camera.name, "type": "perspective",
            "perspective": {"yfov": 2 * math.atan(camera.height / (2 * camera.fy)),
                            "aspectRatio": camera.width / camera.height,
                            "znear": 0.001 * meters_per_unit},
            "extras": {"width": camera.width, "height": camera.height,
                       "fx": camera.fx, "fy": camera.fy, "cx": camera.cx, "cy": camera.cy}})
        builder.node({"name": camera.name, "camera": camera_id,
                      "matrix": transform.flatten(order="F").tolist()})
    diagnostics.update(export_lights=include_lights, area_lights=len(lights), cameras=len(doc.get("cameras", [])),
                       omitted_cameras=omitted_cameras, meters_per_unit=meters_per_unit)
    doc["asset"]["extras"] = diagnostics
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".glb.tmp")
    try:
        builder.write(temporary)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    for suffix, data in pngs.items():
        output_path.with_name(f"{output_path.stem}_{suffix}.png").write_bytes(data)
    print(f"Scene saved at {output_path} ({len(lights)} area lights, "
          f"{len(doc.get('cameras', []))} cameras)", flush=True)
    return output_path
