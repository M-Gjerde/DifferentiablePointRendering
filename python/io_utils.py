from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path

import imageio.v3 as iio
import matplotlib
import numpy as np
import torch
import OpenEXR
import Imath
from PIL import Image, ImageCms
from dataclasses import asdict, is_dataclass

from run_config import write_run_config
from terminal_output import print_status


SUPPORTED_TARGET_IMAGE_SUFFIXES = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".webp",
    ".exr",
    ".hdr",
)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Decode continuous sRGB values into linear-light sRGB/Rec.709."""
    encoded = np.asarray(rgb, dtype=np.float32)
    power_base = np.maximum((encoded + 0.055) / 1.055, 0.0)
    linear = np.where(
        encoded <= 0.04045,
        encoded / 12.92,
        np.power(power_base, 2.4),
    )
    return linear.astype(np.float32, copy=False)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Encode linear-light sRGB/Rec.709 values with the sRGB transfer function."""
    linear = np.asarray(rgb, dtype=np.float32)
    non_negative = np.maximum(linear, 0.0)
    encoded = np.where(
        non_negative <= 0.0031308,
        12.92 * non_negative,
        1.055 * np.power(non_negative, 1.0 / 2.4) - 0.055,
    )
    return encoded.astype(np.float32, copy=False)


def _normalize_image_samples(image: np.ndarray) -> np.ndarray:
    samples = np.asarray(image)
    if np.issubdtype(samples.dtype, np.bool_):
        return samples.astype(np.float32)
    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        if info.min < 0 and samples.size and np.min(samples) >= 0:
            observed_max = int(np.max(samples))
            scale = 255.0 if observed_max <= 255 else 65535.0
        else:
            scale = float(info.max)
        return samples.astype(np.float32) / scale
    return samples.astype(np.float32)


def _as_rgb_image(image: np.ndarray, path: Path) -> np.ndarray:
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] > 3:
        image = image[..., :3]

    if image.ndim != 3 or image.shape[2] != 3:
        raise RuntimeError(f"Target image '{path}' must be HxWx3, got shape {image.shape}")
    return image


def _load_icc_converted_srgb(path: Path) -> np.ndarray | None:
    """Return ICC-managed sRGB samples, or None when the image has no profile."""
    try:
        with Image.open(path) as source_image:
            icc_bytes = source_image.info.get("icc_profile")
            if not icc_bytes:
                return None
            source_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            srgb_profile = ImageCms.createProfile("sRGB")
            converted = ImageCms.profileToProfile(
                source_image.convert("RGB"),
                source_profile,
                srgb_profile,
                outputMode="RGB",
            )
            return _normalize_image_samples(np.asarray(converted))
    except (OSError, ImageCms.PyCMSError) as exception:
        print_status(
            f"Warning: could not apply embedded ICC profile for '{path}': {exception}. "
            "Falling back to untagged sRGB interpretation."
        )
        return None


def save_gradient_sign_png_py(
        file_path: Path,
        rgba32f: np.ndarray,  # (H,W,4) float32
        adjoint_spp: float = 32.0,
        abs_quantile: float = 0.99,
        flip_y: bool = True,
) -> bool:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    img = np.asarray(rgba32f, dtype=np.float32, order="C")
    if img.ndim != 3 or img.shape[2] < 3:
        return False

    rgb = img[..., :3] / float(max(adjoint_spp, 1e-8))
    scalar = np.mean(rgb, axis=2)
    scalar[~np.isfinite(scalar)] = 0.0

    finite_abs = np.abs(scalar[np.isfinite(scalar)])
    if finite_abs.size:
        q = np.clip(abs_quantile, 0.0, 1.0)
        scale_abs = np.quantile(finite_abs, q) if q < 1.0 else finite_abs.max()
        if not (np.isfinite(scale_abs) and scale_abs > 0.0):
            scale_abs = 1.0
    else:
        scale_abs = 1.0
    norm = np.clip(scalar / scale_abs, -1.0, 1.0)

    cmap = matplotlib.colormaps["seismic"]
    t = 0.5 * (norm + 1.0)
    rgba = cmap(t, bytes=True)
    out = rgba[..., :3]

    if flip_y:
        out = np.flipud(out)
    iio.imwrite(str(file_path), out)
    return True


def load_target_image(
        path: Path,
        color_space: str = "auto",
        log_color_interpretation: bool = True,
) -> np.ndarray:
    """Load a target into the canonical linear-light sRGB/Rec.709 working space.

    ``auto`` honors embedded ICC profiles for ordinary images, treats untagged
    integer images as sRGB, and treats floating-point/EXR/HDR images as linear.
    ``srgb`` and ``linear`` explicitly override that inference.
    """
    path = Path(path)
    requested_color_space = str(color_space).strip().lower()
    if requested_color_space not in {"auto", "srgb", "linear"}:
        raise ValueError(
            f"Unsupported target color space '{color_space}'; expected auto, srgb, or linear"
        )

    suffix = path.suffix.lower()
    icc_srgb = None
    if requested_color_space == "auto" and suffix not in {".exr", ".hdr"}:
        icc_srgb = _load_icc_converted_srgb(path)

    if icc_srgb is not None:
        image = _as_rgb_image(icc_srgb, path)
        interpreted_color_space = "srgb"
        interpretation = "embedded ICC profile converted to sRGB"
    else:
        if suffix == ".exr":
            raw_image = read_rgb_exr(path)
        else:
            raw_image = iio.imread(path.as_posix())
        raw_image = _as_rgb_image(np.asarray(raw_image), path)
        raw_is_floating_point = np.issubdtype(raw_image.dtype, np.floating)
        image = _normalize_image_samples(raw_image)

        if requested_color_space == "auto":
            interpreted_color_space = (
                "linear" if suffix in {".exr", ".hdr"} or raw_is_floating_point else "srgb"
            )
            interpretation = (
                "floating-point/HDR input"
                if interpreted_color_space == "linear"
                else "untagged integer input"
            )
        else:
            interpreted_color_space = requested_color_space
            interpretation = "explicit override"

    if interpreted_color_space == "srgb":
        image = srgb_to_linear(image)

    if log_color_interpretation:
        print_status(
            f"    color: {interpretation} interpreted as {interpreted_color_space}; "
            "training copy converted to linear sRGB"
        )
    return np.ascontiguousarray(image, dtype=np.float32)


def read_rgb_exr(
        exr_path: Path,
        apply_exposure_stops: float | None = None,
) -> np.ndarray:
    """
    Read a linear RGB EXR into a float32 HxWx3 array.

    exr_path: path to .exr file
    apply_exposure_stops:
        - None: return raw linear values
        - float: multiply image by 2**stops (optional convenience)

    Returns:
        img_f32: HxWx3, dtype float32, linear RGB
    """

    exr_path = Path(exr_path)
    exr = OpenEXR.InputFile(str(exr_path))
    header = exr.header()

    dw = header["dataWindow"]
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    # Determine pixel type (FLOAT or HALF)
    channel_info = header["channels"]["R"]
    pixel_type = channel_info.type

    # Read planar channels
    r_bytes = exr.channel("R", pixel_type)
    g_bytes = exr.channel("G", pixel_type)
    b_bytes = exr.channel("B", pixel_type)

    if pixel_type == Imath.PixelType(Imath.PixelType.FLOAT):
        np_type = np.float32
    elif pixel_type == Imath.PixelType(Imath.PixelType.HALF):
        np_type = np.float16
    else:
        raise ValueError(f"Unsupported EXR pixel type: {pixel_type}")

    # Convert to numpy and reshape
    r = np.frombuffer(r_bytes, dtype=np_type).reshape(height, width)
    g = np.frombuffer(g_bytes, dtype=np_type).reshape(height, width)
    b = np.frombuffer(b_bytes, dtype=np_type).reshape(height, width)

    # Stack to HxWx3 and promote to float32
    img = np.stack([r, g, b], axis=-1).astype(np.float32)

    if apply_exposure_stops is not None:
        img = img * (2.0 ** float(apply_exposure_stops))

    return img


def save_linear_raw_exr(path: Path, rgb: np.ndarray) -> None:
    """Loss-input RGB as lossless FLOAT channels; no display/alpha conversion.

    Preserve HDR, negative and non-finite samples and their original row order.
    RGB only deliberately avoids automatic alpha compositing in EXR inspectors.
    """
    image = np.asarray(rgb, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
        raise ValueError("Expected a nonempty HxWx3 linear RGB image")
    height, width = image.shape[:2]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = OpenEXR.Header(width, height)
    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    header["channels"] = {name: Imath.Channel(pixel_type) for name in "RGB"}
    header["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    output = OpenEXR.OutputFile(str(path), header)
    try:
        output.writePixels({name: np.ascontiguousarray(image[..., channel]).tobytes()
                            for channel, name in enumerate("RGB")})
    finally:
        output.close()


def save_render(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.asarray(rgb, dtype=np.float32)
    img = np.clip(img, 0.0, 1.0)
    img_u8 = (img * 255.0).clip(0, 255).astype(np.uint8)
    iio.imwrite(path.as_posix(), img_u8)


def _normalize_quaternions_np(q: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32, order="C")

    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError(f"Expected rotations to have shape (N,4), got {q.shape}")

    norms = np.linalg.norm(q, axis=1, keepdims=True)
    finite = np.isfinite(q).all(axis=1, keepdims=True)
    valid = finite & (norms > eps)

    fallback = np.zeros_like(q, dtype=np.float32)
    fallback[:, 0] = 1.0

    q_normalized = q / np.maximum(norms, eps)
    q_normalized = np.where(valid, q_normalized, fallback)

    # Canonicalize sign. q and -q represent the same rotation.
    q_normalized = np.where(q_normalized[:, 0:1] < 0.0, -q_normalized, q_normalized)

    return q_normalized.astype(np.float32, copy=False)


def read_surfel_groups(path: Path, point_count: int) -> tuple[str, ...]:
    """Keep the viewer's groups and area flags within the emitter prefix."""
    groups = []
    with path.open("rb") as stream:
        for line in stream:
            if line.strip() == b"end_header":
                return tuple(groups)
            if line.startswith(b"comment normalize_emitter_area "):
                index = line.split(maxsplit=2)[-1].strip()
                if index.isdigit() and int(index) < point_count:
                    groups.append(f"normalize_emitter_area {int(index)}")
                continue
            if not line.startswith(b"comment group "):
                continue
            fields = line.split(maxsplit=4)
            if len(fields) != 5:
                continue
            try:
                first, count = map(int, fields[2:4])
            except ValueError:
                continue
            # Match the native PLY loader's bounds checks and keep names with spaces.
            if first >= 0 and count > 0 and first + count <= point_count:
                name = fields[4].strip().decode("utf-8")
                groups.append(f"group {first} {count} {name}")
    raise ValueError(f"Missing end_header in surfel PLY {path}")


def remap_surfel_groups(
        groups: tuple[str, ...], keep_mask: np.ndarray, source_indices: np.ndarray | None,
) -> tuple[str, ...]:
    """Carry emitter groups and area flags through pruning and child appends."""
    if not groups:
        return ()
    parents = np.flatnonzero(keep_mask)
    if source_indices is not None and source_indices.size:
        # Child indices refer to the rows before pruning.
        parents = np.concatenate((parents, source_indices))
    if not parents.size:
        return ()

    names = np.full(keep_mask.size, None, dtype=object)
    normalized = np.zeros(keep_mask.size, dtype=bool)
    for comment in groups:
        if comment.startswith("normalize_emitter_area "):
            normalized[int(comment.split()[1])] = True
        else:
            _, first, count, name = comment.split(maxsplit=3)
            rows = names[int(first):int(first) + int(count)]
            # The viewer ignores later groups overlapping an existing cluster.
            if not any(rows):
                rows[:] = name

    # Children from different groups can be interleaved. Emit one range for
    # each contiguous run without changing the order of the checkpoint rows.
    labels = names[parents]
    bounds = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, parents.size]
    result = [f"group {start} {end - start} {labels[start]}"
              for start, end in zip(bounds[:-1], bounds[1:]) if labels[start] is not None]
    result.extend(f"normalize_emitter_area {index}" for index in np.flatnonzero(normalized[parents]))
    return tuple(result)


def save_gaussians_to_ply(
        file_path: Path,
        positions: torch.Tensor,
        rotations: torch.Tensor,
        scales: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        betas: torch.Tensor,
        powers: torch.Tensor,
        densification_origins: np.ndarray | None = None,
        primitive_ages: np.ndarray | None = None,
        densification_position_signals: np.ndarray | None = None,
        densification_position_sample_counts: np.ndarray | None = None,
        densification_position_threshold: float | np.ndarray | None = None,
        *,
        surfel_groups: tuple[str, ...] = (),
        emitter_amplitudes: np.ndarray | None = None,
        emitter_cone_angles: np.ndarray | None = None,
        roughness: torch.Tensor | None = None,
        metalness: torch.Tensor | None = None,
) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)

    pos = np.asarray(positions.detach().cpu().numpy(), dtype=np.float32, order="C")
    rot = _normalize_quaternions_np(rotations.detach().cpu().numpy())
    sc = np.asarray(scales.detach().cpu().numpy(), dtype=np.float32, order="C")
    col = np.asarray(colors.detach().cpu().numpy(), dtype=np.float32, order="C")
    opa = np.asarray(opacities.detach().cpu().numpy(), dtype=np.float32, order="C").reshape(-1)
    beta_values = np.asarray(betas.detach().cpu().numpy(), dtype=np.float32, order="C").reshape(-1)
    power_values = np.asarray(powers.detach().cpu().numpy(), dtype=np.float32, order="C").reshape(-1)

    num_points = pos.shape[0]
    material_values = {}
    selected = power_values > 0
    if emitter_amplitudes is not None:
        amplitudes = np.asarray(emitter_amplitudes, dtype=np.float32)
        if amplitudes.shape != (np.count_nonzero(selected), 3) or not np.all(np.isfinite(amplitudes) & (amplitudes >= 0)):
            raise ValueError("Expected three finite nonnegative spectral amplitudes per emitter")
        emission = np.zeros((num_points, 3), dtype=np.float32)
        emission[selected] = amplitudes
        for k, name in enumerate(("emission_r", "emission_g", "emission_b")):
            material_values[name] = emission[:, k]
    if emitter_cone_angles is not None:
        angles = np.asarray(emitter_cone_angles, dtype=np.float32)
        if angles.shape != (np.count_nonzero(selected),) or not np.all((0 <= angles) & (angles <= 180)):
            raise ValueError("Expected one emission cone angle in [0, 180] per emitter")
        cone_degrees = np.full(num_points, 180, dtype=np.float32)
        cone_degrees[selected] = angles
        material_values["emission_cone_deg"] = cone_degrees
    for name, tensor in (("roughness", roughness), ("metalness", metalness)):
        if tensor is not None:
            values = tensor.detach().cpu().numpy().reshape(-1)
            if values.size != num_points or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
                raise ValueError(f"Expected one finite {name} value in [0,1] per surfel")
            material_values[name] = values
    origin_values: np.ndarray | None = None
    if densification_origins is not None:
        origin_values = np.asarray(densification_origins, dtype=np.uint8).reshape(-1)
        if origin_values.shape[0] != num_points:
            raise ValueError(
                "Expected densification_origins to have one value per point, got "
                f"{origin_values.shape[0]} for {num_points} points"
            )
    age_values: np.ndarray | None = None
    if primitive_ages is not None:
        age_values = np.asarray(primitive_ages, dtype=np.uint32).reshape(-1)
        if age_values.shape[0] != num_points:
            raise ValueError(
                "Expected primitive_ages to have one value per point, got "
                f"{age_values.shape[0]} for {num_points} points"
            )
    position_signal_values: np.ndarray | None = None
    position_sample_count_values: np.ndarray | None = None
    position_threshold_values: np.ndarray | None = None
    position_metadata = (
        densification_position_signals is not None
        or densification_position_sample_counts is not None
        or densification_position_threshold is not None
    )
    if position_metadata:
        if (
            densification_position_signals is None
            or densification_position_sample_counts is None
            or densification_position_threshold is None
        ):
            raise ValueError(
                "Position densification metadata requires signals, sample counts, and threshold"
            )
        position_signal_values = np.asarray(
            densification_position_signals, dtype=np.float32,
        ).reshape(-1)
        position_sample_count_values = np.asarray(
            densification_position_sample_counts, dtype=np.uint32,
        ).reshape(-1)
        if position_signal_values.shape[0] != num_points:
            raise ValueError(
                "Expected densification_position_signals to have one value per point, got "
                f"{position_signal_values.shape[0]} for {num_points} points"
            )
        if position_sample_count_values.shape[0] != num_points:
            raise ValueError(
                "Expected densification_position_sample_counts to have one value per point, got "
                f"{position_sample_count_values.shape[0]} for {num_points} points"
            )
        threshold_array = np.asarray(densification_position_threshold, dtype=np.float32)
        if threshold_array.ndim == 0:
            position_threshold_values = np.full(
                (num_points,), float(threshold_array), dtype=np.float32
            )
        else:
            position_threshold_values = threshold_array.reshape(-1)
            if position_threshold_values.shape[0] != num_points:
                raise ValueError(
                    "Expected densification_position_threshold to be scalar or have "
                    f"one value per point, got {position_threshold_values.shape[0]} "
                    f"for {num_points} points"
                )
        if (not np.all(np.isfinite(position_threshold_values)) or
                np.any(position_threshold_values <= 0.0)):
            raise ValueError(
                "densification_position_threshold values must be finite and positive"
            )

    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Expected positions to have shape (N,3), got {pos.shape}")

    if rot.ndim != 2 or rot.shape[1] != 4:
        raise ValueError(f"Expected rotations to have shape (N,4), got {rot.shape}")

    if sc.ndim != 2 or sc.shape[1] < 2:
        raise ValueError(f"Expected scales to have at least 2 components per point, got {sc.shape}")

    if col.ndim != 2 or col.shape[1] != 3:
        raise ValueError(f"Expected colors to have shape (N,3), got {col.shape}")

    if not (
        rot.shape[0]
        == sc.shape[0]
        == col.shape[0]
        == opa.shape[0]
        == beta_values.shape[0]
        == power_values.shape[0]
        == num_points
    ):
        raise ValueError(
            "Inconsistent point counts between "
            "positions/rotations/scales/colors/opacities/betas/powers"
        )

    # Use the same ordered columns for the header and the rows. A missing
    # scalar shifts all subsequent properties, including emitter amplitudes.
    columns = {
        "x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2],
        "rot_w": rot[:, 0], "rot_x": rot[:, 1], "rot_y": rot[:, 2], "rot_z": rot[:, 3],
        "su": sc[:, 0], "sv": sc[:, 1],
        "albedo_r": col[:, 0], "albedo_g": col[:, 1], "albedo_b": col[:, 2],
        "opacity": opa, "beta": beta_values, "power": power_values,
        **material_values,
    }
    if origin_values is not None:
        columns["densification_origin"] = origin_values
    if age_values is not None:
        columns["primitive_age"] = age_values
    if position_signal_values is not None:
        columns["densification_position_signal"] = position_signal_values
        columns["densification_position_sample_count"] = position_sample_count_values
        columns["densification_position_threshold"] = position_threshold_values
    row_format = " ".join(
        "%.1f" if name in ("densification_origin", "primitive_age") else "%.9g" for name in columns
    ) + "\n"

    temporary_file_path: Path | None = None
    try:
        # Publish snapshots only after the complete file has been flushed and closed.
        # The temporary file lives beside the destination so os.replace is atomic.
        with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=file_path.parent,
                prefix=f".{file_path.name}.",
                suffix=".tmp",
                delete=False,
        ) as f:
            temporary_file_path = Path(f.name)
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write("comment Quaternion surfels: position, rotation quaternion, scales, diffuse albedo, opacity\n")
            f.writelines(f"comment {group}\n" for group in surfel_groups)
            f.write(f"element vertex {num_points}\n")
            # The native loader expects float properties even for integer metadata.
            for name in columns:
                f.write(f"property float {name}\n")
            f.write("end_header\n")
            f.writelines(row_format % row for row in zip(*columns.values(), strict=True))

            f.flush()
            os.fsync(f.fileno())

        os.replace(temporary_file_path, file_path)
        temporary_file_path = None
    finally:
        if temporary_file_path is not None:
            temporary_file_path.unlink(missing_ok=True)

def _jsonify_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonify_value(sub_value) for key, sub_value in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify_value(item) for item in value]
    return value


def resolve_existing_path(path: Path, description: str) -> Path:
    resolved_path = path.expanduser().resolve()

    if not resolved_path.exists():
        raise FileNotFoundError(f"Could not find {description}: {resolved_path}")

    return resolved_path


def resolve_dataset_file(dataset_folder: Path, filename: str, description: str) -> Path:
    file_path = dataset_folder / filename

    if not file_path.is_file():
        raise FileNotFoundError(f"Could not find {description}: {file_path}")

    return file_path.resolve()


def training_exposure(dataset_folder: Path) -> dict | None:
    """Read an explicit linear sensor target, leaving other capture layouts alone."""
    manifest = Path(dataset_folder) / "exposures.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text())
    target = data.get("pbdr_training") if isinstance(data, dict) else None
    if target is None:
        return None
    directory = Path(target["directory"])
    gain = float(target["multiplier"])
    if (target["encoding"] != "linear_rgb16" or not np.isfinite(gain) or gain <= 0
            or directory.is_absolute() or ".." in directory.parts or directory.parts[:1] != ("images",)):
        raise ValueError(f"Invalid PBdR training exposure in {manifest}")
    return target


def load_exposed_rgb16(path: Path, exposure: dict) -> np.ndarray:
    """Preserve all 16 bits and the same scene-linear scale as the fitted lights."""
    import cv2

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.ndim != 3 or raw.shape[-1] != 3:
        raise ValueError(f"Expected a three-channel RGB16 image at {path}")
    return np.ascontiguousarray(raw[..., ::-1], dtype=np.float32) / (65535.0 * float(exposure["multiplier"]))


def mask_saturated_targets(targets: dict, weights: dict, exposure: dict) -> dict:
    """Give zero RGB weight to any pixel with a censored channel."""
    limit = np.float32(1.0 / float(exposure["multiplier"]))
    result = {}
    for name, image in targets.items():
        valid = image[..., :3].max(axis=-1) < limit
        weight = np.asarray(weights.get(name, 1.0), dtype=np.float32)
        if weight.shape == (*valid.shape, 1):
            weight = weight[..., 0]
        result[name] = np.ascontiguousarray(valid * weight, dtype=np.float32)
    return result


def dataset_image_directory(dataset_folder: Path) -> Path:
    exposure = training_exposure(dataset_folder)
    if exposure is not None:
        return Path(dataset_folder) / exposure["directory"]
    images = Path(dataset_folder) / "images"
    primary = images / "exposure_0ev"
    return primary if primary.is_dir() else images


def _validate_emitter_surfels(path: Path) -> None:
    from plyfile import PlyData, PlyParseError

    if not path.is_file():
        raise FileNotFoundError(f"Missing emitter surfels at {path}. Run dataset_utils/sample_emitter_surfels.py first.")
    try:
        powers = PlyData.read(path)["vertex"]["power"]
    except (PlyParseError, KeyError, ValueError) as error:
        raise ValueError(f"Expected a surfel PLY with vertex power values at {path}") from error
    if not powers.size or not np.all(np.isfinite(powers) & (powers > 0)):
        raise ValueError(f"Emitter reconstruction requires a nonempty PLY with power > 0 on every surfel: {path}")


def configure_paths_from_dataset_folder(config) -> None:
    dataset_folder = resolve_existing_path(Path(config.dataset_path), "dataset folder")

    if not dataset_folder.is_dir():
        raise RuntimeError(f"--dataset-path must point to a dataset folder: {dataset_folder}")

    images_folder = dataset_image_directory(dataset_folder)
    if not images_folder.is_dir():
        raise RuntimeError(f"Dataset folder is missing images folder: {images_folder}")

    if not config.scene_xml_is_explicit:
        config.scene_xml = str(resolve_dataset_file(dataset_folder, "scene.xml", "scene XML"))

    if getattr(config, "emitter_reconstruction", False):
        points = (Path(config.pointcloud_ply).expanduser().resolve() if config.pointcloud_ply_is_explicit
                  else dataset_folder / "emitter_surfels.ply")
        _validate_emitter_surfels(points)
        config.pointcloud_ply = str(points)
        masks = dataset_folder / "masks"
        if not masks.is_dir():
            raise FileNotFoundError(f"Missing emitter masks at {masks}. Run dataset_utils/emitter_masks.py first.")
    elif not config.pointcloud_ply_is_explicit:
        config.pointcloud_ply = str(resolve_dataset_file(dataset_folder, "points.ply", "pointcloud PLY"))

    config.dataset_path = dataset_folder
    # A portable dataset owns its optional ground-truth geometry.
    local_ground_truth = dataset_folder / "gt.ply"
    if config.ground_truth is None and getattr(config, "auto_dataset_ground_truth", True) and local_ground_truth.is_file():
        # The lamp archives tag reference-only bulb meshes in the PLY header.
        # Auto-scoring a full scene against just its light is meaningless.
        with local_ground_truth.open("rb") as stream:
            header = stream.read(1024).split(b"end_header", 1)[0]
        if b"comment Emitter ground truth only." not in header:
            config.ground_truth = local_ground_truth.resolve()

def resolve_output_dir(output_dir: Path, output_dir_is_explicit: bool) -> Path:
    python_project_dir = Path(__file__).resolve().parent
    output_dir = Path(output_dir).expanduser()

    if output_dir.is_absolute():
        return output_dir.resolve()

    default_output_root = python_project_dir / "OptimizationOutput"

    if not output_dir_is_explicit:
        return default_output_root.resolve()

    if output_dir.parts and output_dir.parts[0] == "OptimizationOutput":
        return (python_project_dir / output_dir).resolve()

    return (default_output_root / output_dir).resolve()

def save_run_config(
    output_dir: Path,
    config,
    run_folder_name: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    optimization_config_dict = asdict(config) if is_dataclass(config) else dict(config)
    renderer_settings = config.renderer_settings
    renderer_settings_dict = renderer_settings.as_dict(config)
    optimization_config_dict.pop("renderer_settings", None)

    run_config = {
        "run_folder_name": run_folder_name,
        "transport_score_unit": "per_view",
        "assets_root": str(Path(config.assets_root).resolve()),
        "scene_xml": config.scene_xml,
        "initial_pointcloud_ply": config.pointcloud_ply,
        "dataset_path": str(config.dataset_path),
        "output_dir": str(Path(config.output_dir).resolve()),
        "optimization_config": _jsonify_value(optimization_config_dict),
        "renderer_config": _jsonify_value(asdict(renderer_settings)),
        "renderer_settings": _jsonify_value(renderer_settings_dict),
    }

    run_config["training_path_sample_stride"] = renderer_settings.path_stride()
    run_config_path = write_run_config(output_dir, run_config)
    print_status(f"Saved run config: {run_config_path}")
