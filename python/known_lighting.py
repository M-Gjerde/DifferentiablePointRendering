"""Calibrate RGB, regularization and densification against the horse scene."""
from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from plyfile import PlyData

_LUMINANCE = np.array([.2126, .7152, .0722])


def _vec(text):
    xyz = np.asarray([float(x) for x in text.split(",")])
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Expected three finite coordinates")
    return xyz


def _mesh_flux(root, xml, assets_root):
    """Integrate both hemispheres of each Lambertian triangle in world space."""
    total = 0.
    count = 0
    emitters = root.findall(".//emitter")
    for shape in root.findall("shape"):
        e = shape.find("emitter")
        if e is None:
            continue
        if (shape.get("type") != "ply" or shape.find("transform") is not None
                or e.get("type") != "area"
                or e.find("boolean[@name='two_sided']") is None
                or e.find("boolean[@name='two_sided']").get("value") != "true"):
            raise ValueError("Expected two-sided area lights in world coordinates")
        color = e.find("rgb[@name='radiance']")
        filename = shape.find("string[@name='filename']")
        if color is None or filename is None or e.find("float[@name='power']") is not None:
            raise ValueError("Expected area light mesh filename and explicit RGB radiance")
        rgb = _vec(color.attrib["value"])
        if min(rgb) < 0:
            raise ValueError("Radiance must be nonnegative")
        mesh = Path(filename.attrib["value"])
        path = xml.parent / mesh
        if not path.is_file() and not mesh.is_absolute():
            path = Path(assets_root) / mesh
        light = PlyData.read(path)
        xyz = np.column_stack([light["vertex"][n] for n in "xyz"]).astype("d")
        triangles = np.stack(light["face"]["vertex_indices"])
        if triangles.shape[1:] != (3,):
            raise ValueError("Triangulate emitter surfaces before measuring gain")
        a, b, c = xyz[triangles].transpose(1, 0, 2)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
        total += 2 * np.pi * area * (rgb @ _LUMINANCE)
        count += 1
    if not count or count != len(emitters):
        raise ValueError("Every emitter must be supported")
    return float(total)


def axis_center(cameras):
    if len(cameras) < 2:
        raise ValueError("Need at least two training views")
    o, d = cameras.transpose(1, 0, 2)
    lengths = np.linalg.norm(d, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Zero camera direction")
    d = d / lengths[:, None]
    p = np.eye(3) - d[:, :, None] * d[:, None, :]
    if np.linalg.cond(p.sum(axis=0)) > 1e6:
        raise ValueError("Optical axes do not determine a stable center")
    center = np.linalg.solve(p.sum(axis=0), np.einsum("ijk,ik->j", p, o))
    if np.any(np.sum((center - o) * d, axis=1) <= 0):
        raise ValueError("Capture does not face a common viewing region")
    return center


def _surfel_flux(root, config):
    """Integrate one-sided beta surfels over their full emission cones."""
    if root.find(".//emitter") is not None:
        raise ValueError("Expected only the reconstructed surfels to emit light")
    # Read the actual training cloud, including on resume after the source run has moved.
    points = PlyData.read(config.pointcloud_ply)["vertex"].data
    lights = points[points["power"] > 0]
    if not len(lights):
        raise ValueError("No fixed emitter surfels in the training cloud")

    # Integrate the renderer's opacity * (1 - r²) ** (4 * exp(beta)) profile.
    beta = np.minimum(lights["beta"].astype(float), -0.5)  # capSurfelBeta
    area = np.pi * lights["su"].astype(float) * lights["sv"]
    area *= np.clip(lights["opacity"], 0, 1) / (1 + 4 * np.exp(beta))
    # Integral of cos(theta) over a cone with half-angle theta_max is pi sin²(theta_max).
    if "emission_cone_deg" in lights.dtype.names:
        angle = lights["emission_cone_deg"].astype(float)
        if np.any((angle < 0) | (angle > 180)):
            raise ValueError("Expected full emission angles in [0, 180] degrees")
        area *= np.sin(np.deg2rad(angle / 2)) ** 2
    response = config.renderer_settings.emitter_response_matrix
    if response is None:
        from pale import default_emitter_response
        response = default_emitter_response()
    amplitudes = np.column_stack([lights["emission_" + c] for c in "rgb"])
    luminance = amplitudes @ np.asarray(response, dtype=float).T @ _LUMINANCE
    return float(np.pi * np.sum(luminance * area))


# Three two-sided horse lights (nominally 250 each) and positive pixel RGB RMS
# pooled over the 16 linear 0 EV training images of specular/horse/visible.
REFERENCE_LEVEL = 749.9997752409024
REFERENCE_MEDIAN = 0.4838872349454586
REFERENCE_P75 = 0.6469163075455882
_REGULARIZER_WEIGHTS = (
    "alpha_loss_weight", "depth_distort_weight", "normal_consistency_weight",
    "intra_slab_depth_weight", "mls_weight",
)


def _target_rms_percentiles(target_images):
    """Pool pixels across training cameras, excluding black backgrounds and alpha."""
    positive = []
    for image in target_images.values():
        rgb = image[..., :3]
        rms = np.einsum("...i,...i->...", rgb, rgb, dtype=np.float64)
        rms /= 3.0
        np.sqrt(rms, out=rms)
        values = rms[np.isfinite(rms) & (rms > 0)]
        if values.size:
            positive.append(values)
    if not positive:
        raise ValueError("Known lighting requires positive finite target RGB RMS. "
                         "Check the training images or use --radiance-scaling unscaled.")
    return np.percentile(np.concatenate(positive), [50, 75], overwrite_input=True).tolist()


def scaled_regularizer_weights(parameters, scale):
    """Convert base weights from a preset or a partial viewer edit to training units."""
    return {name: parameters[name] * scale for name in _REGULARIZER_WEIGHTS if name in parameters}


def resolve_radiance(config, target_images):
    """Return a scaled copy. Saved run configs retain base units for reload and resume."""
    if config.radiance_scaling == "unscaled":
        return config, None
    if config.radiance_scaling != "known_lighting":
        raise ValueError(f"Unknown radiance scaling mode {config.radiance_scaling!r}")
    if (config.rgb_objective not in ("linear", "huber", "relative_huber") or config.target_color_space != "linear"
            or not config.use_device_training_step or config.optimizer_type != "adam"
            or config.learning_rate_emission != 0 or config.optimize_emitter_geometry
            or not config.densification_image_space
            or config.densification_full_gradient_norm or config.densification_fixed_radiance):
        raise ValueError("Known lighting requires fixed lamps, linear RGB with Huber, relative Huber or L2, device Adam "
                         "and image-space densification. Otherwise use --radiance-scaling unscaled.")
    try:
        xml = Path(config.scene_xml)
        root = ET.parse(xml).getroot()
        if config.emitter_reconstruction_output is not None:
            flux = _surfel_flux(root, config)
        else:
            flux = _mesh_flux(root, xml, config.assets_root)
        if not np.isfinite(flux) or flux <= 0:
            raise ValueError("Expected finite positive emitted flux")
    except (ValueError, KeyError, OSError, ET.ParseError) as error:
        raise ValueError(f"Cannot calibrate known lighting from {config.scene_xml}: {error}. "
                         "Use --radiance-scaling unscaled for unsupported scenes.") from error
    # Keep the existing RGB objective and Adam units. Only the penalties and
    # the densification window use statistics of the training images.
    ratio = float(np.float32(flux) / np.float32(REFERENCE_LEVEL))
    median, p75 = _target_rms_percentiles(target_images)
    median_ratio = median / REFERENCE_MEDIAN
    p75_ratio = p75 / REFERENCE_P75
    (density_flux, density_p75), (reg_flux, reg_median) = config.known_lighting_weights()
    # Average the two horse-relative scales before squaring for the penalty weights.
    regularization_ratio = reg_flux * ratio + reg_median * median_ratio
    regularization_scale = regularization_ratio * regularization_ratio
    # The exponents sum to one so uniform lighting changes still scale scores by 1/s².
    densification_ratio = ratio**density_flux * p75_ratio**density_p75
    densification_squared = densification_ratio * densification_ratio
    f = np.finfo(np.float32)
    if not (float(f.tiny) / 1e-8) ** 0.5 <= ratio <= (1.0 / float(f.tiny)) ** 0.5:
        raise ValueError("Radiance ratio outside the supported float32 range")
    if not (f.tiny <= regularization_scale <= f.max
            and 1.0 / float(f.max) <= densification_squared <= 1.0 / float(f.tiny)):
        raise ValueError("Target radiance scaling outside the supported float32 range")
    fields = {"rgb_huber_delta": config.rgb_huber_delta * ratio}
    if config.rgb_objective == "relative_huber":
        fields["rgb_relative_anchor"] = config.rgb_relative_anchor * ratio
        fields["rgb_relative_floor"] = config.rgb_relative_floor * ratio
    fields.update(scaled_regularizer_weights(vars(config), regularization_scale))
    if any(v != 0 and not f.tiny <= abs(v) <= f.max for v in fields.values()):
        raise ValueError("Scaled training settings outside the supported float32 range")
    # Older saved presets enabled the local radiance denominator. Applying
    # both would weight dark pixels twice and change the score units.
    fields["densification_relative_error"] = False
    effective = replace(config, **fields)
    effective.validate()
    return effective, {
        "mode": config.radiance_scaling,
        "method": "flux_median_p75",
        "emitted_flux": flux,
        "ratio": ratio,
        "reference_level": REFERENCE_LEVEL,
        "illumination_level": flux,
        "target_rms_median": median,
        "target_rms_p75": p75,
        "reference_rms_median": REFERENCE_MEDIAN,
        "reference_rms_p75": REFERENCE_P75,
        "median_ratio": median_ratio,
        "regularization_method": "mean_flux_median",
        "regularization_flux_weight": reg_flux,
        "regularization_median_weight": reg_median,
        "regularization_ratio": regularization_ratio,
        "regularization_weight_scale": regularization_scale,
        "p75_ratio": p75_ratio,
        "densification_flux_weight": density_flux,
        "densification_p75_weight": density_p75,
        "densification_ratio": densification_ratio,
        "adam_epsilon": 1e-8 * (ratio * ratio),
        "densification_gradient_scale": 1.0 / densification_squared,
        "highlight_offset": 0.01 * ratio,
        "effective": fields,
    }
