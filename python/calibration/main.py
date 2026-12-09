import argparse
import csv
from pathlib import Path

from matplotlib.colors import to_hex
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize
from scipy.special import erf
import matplotlib.pyplot as plt


# Match Pale/Renderer/EmitterSpectrum.h in PLY field order.
PBDR_BAND_NM = (380.0, 780.0)
PBDR_CENTERS_NM = (610.0, 540.0, 460.0)
PBDR_SIGMAS_NM = (50.0, 40.0, 30.0)
PBDR_MAX_BETA = -0.5


def fit_emitter_rbfs(
    wavelength_nm,
    radiance,
    *,
    centers_nm=PBDR_CENTERS_NM,
    sigmas_nm=PBDR_SIGMAS_NM,
):
    """Fit three fixed Gaussians to spectral radiance in W/(m² sr nm)."""
    wavelength = np.asarray(wavelength_nm, dtype=float)
    measured = np.asarray(radiance, dtype=float)
    centers = np.asarray(centers_nm, dtype=float)
    sigmas = np.asarray(sigmas_nm, dtype=float)

    if wavelength.ndim != 1 or measured.shape != wavelength.shape or wavelength.size < 3:
        raise ValueError("Provide at least three wavelength/radiance pairs.")
    spacing = np.diff(wavelength)
    if not (np.all(np.isfinite(wavelength)) and np.all(np.isfinite(measured))) or np.any(spacing <= 0):
        raise ValueError("Use finite samples on a strictly increasing wavelength grid.")
    if centers.shape != (3,) or sigmas.shape != (3,):
        raise ValueError("Provide exactly three centers and three widths.")
    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(sigmas))) or np.any(sigmas <= 0):
        raise ValueError("Centers must be finite and widths must be finite and positive.")

    weights = np.r_[spacing[0], spacing[:-1] + spacing[1:], spacing[-1]] / 2
    band_radiance = weights @ measured
    if band_radiance <= 0:
        raise ValueError("The measured band integral must be positive.")

    gaussians = np.exp(-0.5 * ((wavelength[:, None] - centers) / sigmas)**2)
    normalizers = weights @ gaussians
    if np.any(normalizers <= 0):
        raise ValueError("Each Gaussian must overlap the sampled wavelength grid.")
    basis = gaussians / normalizers

    span_nm = wavelength[-1] - wavelength[0]
    scale = np.sqrt(weights * span_nm)
    design = scale[:, None] * basis
    target = scale * (measured / band_radiance)

    def loss(fractions):
        residual = design @ fractions - target
        return 0.5 * (residual @ residual), design.T @ residual

    result = minimize(
        loss, np.full(3, 1 / 3), jac=True, method="SLSQP",
        bounds=[(0.0, 1.0)] * 3,
        constraints=[{
            "type": "eq",
            "fun": lambda fractions: fractions.sum() - 1.0,
            "jac": lambda fractions: np.ones_like(fractions),
        }],
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)

    amplitudes = band_radiance * result.x
    return amplitudes, basis @ amplitudes, band_radiance, normalizers


def pbdr_emission_amplitudes(amplitudes, fit_normalizers):
    """Renormalize a fit made with PBdR's fixed centers and widths."""
    lo_nm, hi_nm = PBDR_BAND_NM
    centers_nm = np.asarray(PBDR_CENTERS_NM)
    sigmas_nm = np.asarray(PBDR_SIGMAS_NM)
    scale = np.sqrt(2.0) * sigmas_nm
    pbdr_normalizers = sigmas_nm * np.sqrt(np.pi / 2.0) * (
        erf((hi_nm - centers_nm) / scale) - erf((lo_nm - centers_nm) / scale)
    )
    return amplitudes * (pbdr_normalizers / fit_normalizers)


def load_spectral_irradiance(path):
    """Read paired wavelengths (nm) and spectral irradiance (W/(m² nm))."""
    columns = ("wavelength_nm", "spectral_irradiance")
    samples = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(columns):
            raise ValueError(f"{path}: expected CSV header {','.join(columns)}")
        for row in reader:
            try:
                wavelength = float(row["wavelength_nm"])
                irradiance = float(row["spectral_irradiance"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: expected two numeric values") from error
            if None in row:
                raise ValueError(f"{path}:{reader.line_num}: expected exactly two columns")
            samples.append((wavelength, irradiance))

    if len(samples) < 3:
        raise ValueError(f"{path}: expected at least three wavelength/irradiance pairs")
    return np.asarray(samples, dtype=float).T


def delta_e_2000(reference_lab, fitted_lab):
    """Return CIEDE2000 with unit lightness, chroma, and hue weights."""
    # Equations 2–32 in Sharma et al. (2005), https://doi.org/10.1002/col.20070
    lightness, a, b = np.array([reference_lab, fitted_lab], dtype=float).T
    mean_chroma = np.hypot(a, b).mean()
    chroma_power = mean_chroma**7
    adjusted_a = a * (1 + 0.5 * (1 - np.sqrt(chroma_power / (chroma_power + 25**7))))
    chroma = np.hypot(adjusted_a, b)
    hue = np.mod(np.degrees(np.arctan2(b, adjusted_a)), 360)
    hue[chroma == 0] = 0

    hue_difference = hue[1] - hue[0]
    hue_sum = hue.sum()
    chroma_product = chroma.prod()
    if chroma_product == 0:
        hue_difference = 0
        mean_hue = hue_sum
    elif abs(hue_difference) <= 180 + 1e-12:
        mean_hue = hue_sum / 2
    else:
        hue_difference -= np.copysign(360, hue_difference)
        mean_hue = (hue_sum + 360) / 2 % 360

    delta_hue = 2 * np.sqrt(chroma_product) * np.sin(np.radians(hue_difference / 2))
    mean_chroma = chroma.mean()
    lightness_offset = (lightness.mean() - 50)**2
    hue_weight = (
        1 - 0.17 * np.cos(np.radians(mean_hue - 30))
        + 0.24 * np.cos(np.radians(2 * mean_hue))
        + 0.32 * np.cos(np.radians(3 * mean_hue + 6))
        - 0.20 * np.cos(np.radians(4 * mean_hue - 63))
    )
    lightness_term = (lightness[1] - lightness[0]) / (
        1 + 0.015 * lightness_offset / np.sqrt(20 + lightness_offset)
    )
    chroma_term = (chroma[1] - chroma[0]) / (1 + 0.045 * mean_chroma)
    hue_term = delta_hue / (1 + 0.015 * mean_chroma * hue_weight)
    rotation_angle = 30 * np.exp(-((mean_hue - 275) / 25)**2)
    chroma_power = mean_chroma**7
    rotation = -2 * np.sqrt(chroma_power / (chroma_power + 25**7)) * np.sin(
        np.radians(2 * rotation_angle)
    )
    return np.sqrt(lightness_term**2 + chroma_term**2 + hue_term**2 + rotation * chroma_term * hue_term)


def plot_color_comparison(wavelength_nm, radiance, plot_nm, fitted_spectrum):
    """Compare the two spectra using the CIE 1931 2° standard observer."""
    observer_path = Path(__file__).with_name("cie_1931_2deg.csv")
    observer = np.loadtxt(observer_path, delimiter=",")
    observer_nm = observer[:, 0]
    start = max(wavelength_nm[0], plot_nm[0], observer_nm[0])
    stop = min(wavelength_nm[-1], plot_nm[-1], observer_nm[-1])
    if start >= stop:
        raise ValueError("The spectra must overlap the CIE standard observer wavelength range.")

    sample_nm = np.union1d(observer_nm, wavelength_nm)
    sample_nm = np.r_[start, sample_nm[(sample_nm > start) & (sample_nm < stop)], stop]
    matching = np.column_stack([
        np.interp(sample_nm, observer_nm, channel)
        for channel in observer[:, 1:].T
    ])
    spectra = np.column_stack((
        np.interp(sample_nm, wavelength_nm, radiance),
        np.interp(sample_nm, plot_nm, fitted_spectrum),
    ))
    xyz = trapezoid(spectra[:, :, None] * matching[:, None, :], sample_nm, axis=0)

    # Use one D65 white for both spectra, with its Y set to the measured Y.
    if xyz[0, 1] <= 0:
        raise ValueError("The measured spectrum must yield positive luminance.")
    reference_white = xyz[0, 1] * np.array([0.3127, 0.3290, 0.3583]) / 0.3290
    relative_xyz = xyz / reference_white
    lab_threshold = 6 / 29
    fx, fy, fz = np.where(
        relative_xyz > lab_threshold**3,
        np.cbrt(relative_xyz),
        relative_xyz / (3 * lab_threshold**2) + 4 / 29,
    ).T
    lab = np.column_stack((116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)))
    color_difference = delta_e_2000(*lab)

    # D65 XYZ to linear sRGB, https://www.w3.org/TR/css-color-4/#color-conversion-code
    xyz_to_rgb = np.array([
        [3.24096994, -1.53738318, -0.49861076],
        [-0.96924364, 1.87596750, 0.04155506],
        [0.05563008, -0.20397696, 1.05697151],
    ])
    linear_rgb = xyz @ xyz_to_rgb.T
    peak = np.max(linear_rgb)
    if peak <= 0 or np.any(xyz.sum(axis=1) <= 0):
        raise ValueError("The spectra must yield positive tristimulus totals.")
    scaled_rgb = np.clip(linear_rgb / peak, 0, 1)
    display_rgb = np.where(
        scaled_rgb <= 0.0031308, 12.92 * scaled_rgb, 1.055 * scaled_rgb**(1 / 2.4) - 0.055
    )
    xy = xyz[:, :2] / xyz.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), layout="constrained")
    fig.suptitle(f"CIE 1931 2° color comparison   ·   ΔE₀₀ = {color_difference:.2f}")
    fig.supxlabel(f"{start:g}–{stop:g} nm · Linear interpolation · Shared sRGB display scale")
    for ax, title, rgb, (x, y) in zip(
        axes, ("Measured spectrum", "Sum of fitted RBFs"), display_rgb, xy
    ):
        ax.set_facecolor(rgb)
        ax.set_title(title)
        ax.set_xlabel(f"{to_hex(rgb).upper()}   ·   x = {x:.4f}, y = {y:.4f}")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Fit three RBFs to a spectral irradiance CSV.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("dummy_spectral_irradiance.csv"),
        help="CSV with wavelength_nm and spectral_irradiance (W/(m² nm)) columns",
    )
    parser.add_argument("--beta", type=float, default=-100.0,
                        help="lamp surfel beta (default: -6; PBdR caps it at -0.5)")
    parser.add_argument("--opacity", type=float, default=1.0,
                        help="lamp surfel opacity in (0, 1] (default: 1)")
    args = parser.parse_args()
    if not np.isfinite(args.beta):
        parser.error("--beta must be finite")
    if not 0 < args.opacity <= 1:
        parser.error("--opacity must be greater than 0 and at most 1")
    try:
        wavelength_nm, spectral_irradiance = load_spectral_irradiance(args.csv_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    radius_m = 0.02
    distance_m = 2.0
    factor = (distance_m**2 + radius_m**2) / (np.pi * radius_m**2)
    radiance = factor * spectral_irradiance

    centers_nm = np.asarray(PBDR_CENTERS_NM)
    sigmas_nm = np.asarray(PBDR_SIGMAS_NM)
    amplitudes, fitted_radiance, band_radiance, normalizers = fit_emitter_rbfs(wavelength_nm, radiance)

    plot_nm = np.linspace(wavelength_nm[0], wavelength_nm[-1], 500)
    gaussians = np.exp(-0.5 * ((plot_nm[:, None] - centers_nm) / sigmas_nm)**2)
    components = (gaussians / normalizers) * amplitudes
    fitted_spectrum = components.sum(axis=1)

    radiance_label = r"Spectral radiance (W m$^{-2}$ sr$^{-1}$ nm$^{-1}$)"

    measured_fig, measured_ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    measured_ax.plot(wavelength_nm, radiance, color="#176b85", marker="o")
    measured_ax.set(title="Measured spectral radiance", ylabel=radiance_label)

    components_fig, components_ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    colors = ("#bd4937", "#268264", "#366fbb")
    for center, sigma, component, color in zip(centers_nm, sigmas_nm, components.T, colors):
        components_ax.plot(plot_nm, component, color=color, linewidth=1.8,
                           label=f"{center:g} nm, σ = {sigma:g} nm")
    components_ax.set(title="Fitted RBF components", ylabel=radiance_label, ylim=(0, None))
    components_ax.legend(frameon=False)

    comparison_fig, comparison_ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    comparison_ax.plot(plot_nm, fitted_spectrum, color="#171e2b",
                       linewidth=2.2, label="Sum of fitted RBFs")
    comparison_ax.scatter(wavelength_nm, radiance, s=36, color="#176b85",
                          zorder=4, label="Radiance inferred from samples")
    comparison_ax.vlines(wavelength_nm, fitted_radiance, radiance,
                         color="#8c939b", linewidth=1.2, label="Residuals")
    comparison_ax.set(title="Sampled and fitted spectral radiance", ylabel=radiance_label)
    comparison_ax.legend(frameon=False)

    for ax in (measured_ax, components_ax, comparison_ax):
        ax.set_xlabel("Wavelength (nm)")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    #color_fig = plot_color_comparison(wavelength_nm, radiance, plot_nm, fitted_spectrum)

    print(f"Measured band radiance: {band_radiance:.2f} W/(m² sr)")
    print(f"Sum of fitted amplitudes: {amplitudes.sum():.2f} W/(m² sr)")
    print("Fitted amplitudes:", amplitudes)

    fields = ("emission_r", "emission_g", "emission_b")
    face_average = pbdr_emission_amplitudes(amplitudes, normalizers)
    print("Face-average emission amplitudes (380–780 nm, W/(m² sr)):")
    for field, value in zip(fields, face_average):
        print(f"  {field} = {value:.9g}")

    beta = min(args.beta, PBDR_MAX_BETA)
    # The beta profile's mean over the ellipse is 1 / (1 + 4 exp(beta)).
    correction = (1 + 4 * np.exp(beta)) / args.opacity
    print(f"Corrected PBdR PLY emission amplitudes (380–780 nm, W/(m² sr), "
          f"effective beta = {beta:g}, opacity = {args.opacity:g}, factor = {correction:.9g}):")
    for field, value in zip(fields, face_average * correction):
        print(f"  {field} = {value:.9g}")
    return measured_fig, components_fig, comparison_fig


if __name__ == "__main__":
    main()
    plt.show()
