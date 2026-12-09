# Beta-surfel area lights

A lamp uses the same elliptical support as an ordinary beta surfel. Its quaternion rotates local +Z toward the illuminated half-space. A camera on that side sees the emitting surface directly. Radiance is constant with viewing angle at a fixed point on the surface. The projected-area cosine enters the light transport integral once. The back face can occlude the scene.

## Spectrum and opacity

The lamp has three nonnegative amplitudes, stored as `emission_r`, `emission_g`, and `emission_b` in the surfel PLY. Each multiplies a Gaussian normalized to unit integral from 380 to 780 nm. The centers and standard deviations are fixed.

| Basis | Center (nm) | Standard deviation (nm) |
| --- | ---: | ---: |
| R | 610 | 50 |
| G | 540 | 40 |
| B | 460 | 30 |

For normalized ellipse coordinates $(u,v)$, set $r^2=u^2+v^2$ and $k=4\exp(\mathrm{beta})$. On the front hemisphere inside the ellipse, the spectral radiance is

$$
L_\lambda(u,v)=\mathrm{opacity}\,(1-r^2)^k\sum_j a_j b_j(\lambda).
$$

The renderer caps beta at −0.5 for all surfels, including those loaded from older PLY files. The optimizer constrains trainable beta to [−2, −0.5]. Fixed lamps can use values below −2 for a flatter emission profile.

Emission is zero outside the footprint and on the back hemisphere. The optional PLY field `emission_cone_deg` gives the full emission angle around the surfel normal. At 180° (the default) the lamp emits across the front hemisphere. At 0° it emits no light. Intermediate angles keep radiance constant inside the cone and zero outside. The viewer exposes this in the selected surfel emitter's **Emission cone** slider. The three stored amplitudes give the band-integrated center radiance at unit opacity. With a metric scene and absolute radiometric calibration their units are W m⁻² sr⁻¹. Albedo controls reflection independently.

Use three zero amplitudes on ordinary surfaces. A positive amplitude identifies an emitter. Set the optional `power` field to 1 to keep a designated lamp trainable even when all three amplitudes start at zero. Set finite positive radii `su` and `sv` in scene units. Multiple surfels can model one fixture.

## Calibration and fitting

Build the camera response matrix from measured spectral sensitivities sampled across the full wavelength interval. Each row represents one linear camera channel and each column one lamp basis function. With $M_{cj}=\int S_c(\lambda)b_j(\lambda)d\lambda$, the camera-space center radiance at unit opacity is $M a$.

```python
import pale

# wavelengths_nm has N elements. sensitivity_rgb has shape (N, 3).
response = pale.integrate_emitter_response(wavelengths_nm, sensitivity_rgb)
settings = {"integrator": "direct", "emitter_response_matrix": response, "emitter_samples": 8}
renderer = pale.Renderer(assets_root, scene_xml, surfel_ply, settings)
```

The default matrix uses unit-peak Gaussian camera sensitivities with the centers and widths above. It supplies a relative scale. A viewer preset accepts the same three-by-three `emitter_response_matrix` as training, and an editable snapshot retains it. To transfer a fitted lamp between captures, keep a shared radiometric scale and prepare linear targets corrected for dark level, exposure, gain and lens throughput as appropriate to the calibration. Three RGB measurements constrain emission within the chosen three-function model. A measured spectrum or held-out illumination measurement can test how accurately it represents a particular lamp.

From the Python training directory, enable amplitude updates with, for example,

```bash
python main.py -s /path/to/dataset --lr-emission 0.01 --emitter-samples 4
```

Use `--emitter-response-matrix` followed by a quoted JSON array of three rows to supply a calibration on the command line. The default emission learning rate is zero. A positive rate trains the amplitudes while retaining the specified emitter geometry, opacity and beta. Training checkpoints save the amplitudes. Reuse the saved geometry, amplitudes and calibration to predict illumination in another scene.

## Sampling and existing data

For direct illumination, each pixel uses a randomly shifted Hammersley pattern in radial cumulative probability and azimuth for each lamp. The adjoint uses its own random shifts and replays those samples. Increasing the per-light sample count resolves penumbrae, and increasing forward SPP averages fresh random shifts.

For world-space semi-axis vectors $U,V$, the beta-weighted area is $A_\beta=\pi\lVert U\times V\rVert/(k+1)$. The area sampler uses density $(1-r^2)^k/A_\beta$. It samples azimuth uniformly and draws $r^2=1-(1-\xi)^{1/(k+1)}$ for uniform $\xi$. Shadow rays end at the sampled positions. For a full cone angle $\theta$, the total flux in band $j$ is $\pi A_\beta\,\mathrm{opacity}\,a_j\sin^2(\theta/2)$. Narrowing the cone preserves on-axis radiance and reduces total flux.

The loader converts older scalar-power PLY lights once, using their albedo tint and surface dimensions to derive amplitudes. Old zero-radius placeholders receive a circular radius equal to 1% of their distance to the scene's receiver-bounds center, with a fallback of 0.01 scene units at zero distance. The loader reports this inference. These dimensions and the resulting radiance are an initialization for old data. Use measured dimensions when fitting a real lamp. GLB export writes a one-sided emissive mesh with tessellated beta coverage and includes the three original amplitudes in its node metadata.
