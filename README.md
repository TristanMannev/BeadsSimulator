# Simulated bead videos

This folder contains a small Python module for generating grayscale videos of
moving beads and their ground-truth annotations.

## Contents

- `generator.py` implements bead placement and motion, collisions, rendering,
  video or TIFF output, and annotation saving.
- `__init__.py` exposes the public `generate_bead_video` function.
- `test.ipynb` demonstrates generating a sample and viewing its video, labels,
  and tracks in Napari.

The simulation places beads without initial overlap. Their speed and direction
change smoothly and randomly over time. Beads reflect off the frame edges and
bounce off one another with a small speed loss. Frames show bright, antialiased
beads on a dark background with pixel noise.

## Simulation model

The simulation represents bead `i` by its center position
`p_i = (x_i, y_i)`, direction angle `theta_i`, speed `s_i`, and velocity
`v_i`. Bead size is specified as a diameter; its radius is
`r = bead_size / 2`.

### Smooth random motion

Direction changes through a damped random walk. For each frame, the angular
velocity `omega` and heading are updated as

```text
omega_t = 0.9 * omega_(t-1) + epsilon_theta
theta_t = theta_(t-1) + omega_t
epsilon_theta ~ Normal(0, 0.035^2)
```

The damping keeps turns correlated across frames instead of choosing a new
random direction at every step. Speed is also perturbed smoothly around the
per-bead target speed (`s_bar_i`). By default, every target is the requested
`average_speed` (`s_bar`). Set `individual_speeds=True` to sample each target
independently from a uniform distribution controlled by the fractional
half-range `speed_variability`:

```text
alpha = speed_variability, with 0 <= alpha <= 1
s_bar_i ~ Uniform((1 - alpha) * s_bar, (1 + alpha) * s_bar)
s_{i,t} = clip(
    0.97 * s_{i,t-1} + 0.03 * s_bar_i + epsilon_s,
    0.1 * s_bar_i,
    1.8 * s_bar_i
)
epsilon_s ~ Normal(0, (0.02 * s_bar_i)^2)
```

The velocity components for bead `i` are
`v_i = (s_i cos(theta_i), s_i sin(theta_i))`. Thus, when
`individual_speeds=True`, `average_speed` is the midpoint and expected value
of the initial target-speed distribution; each bead then fluctuates smoothly
around its own target. Direction headings are already independent for each
bead in either mode. The default `speed_variability=0.5` reproduces the range
`0.5 * average_speed` to `1.5 * average_speed`. A value of `0` gives all beads
the same target speed; `1` allows targets from zero to twice `average_speed`.
This parameter is ignored when `individual_speeds=False`. Speeds are measured
in pixels per frame. If `average_speed` is zero, beads remain stationary unless
affected by a collision.

To keep collision checks reliable at higher speeds, each frame is integrated
using

```text
k = max(1, ceil(max_bead_speed / max(r / 2, 0.5)))
delta_t = 1 / k
p <- p + v * delta_t
```

Collision and boundary checks occur after each substep, so the total elapsed
time across the substeps is one frame.

### Walls and bead collisions

At a frame boundary, the affected velocity component changes sign: a horizontal
wall reverses `v_y`, while a vertical wall reverses `v_x`. This reflects beads
without changing their speed. The position is folded back into the frame if a
substep crosses more than one boundary.

Beads are treated as equal-mass circles. When two centers are closer than
`2 * r`, their positions are separated along the line joining their centers.
For an approaching pair, let `n` be the unit vector from bead `i` to bead `j`,
and let

```text
g = (v_j - v_i) dot n
```

If `g < 0`, the collision impulse is

```text
J = -(1 + e) * g / 2
v_i <- v_i - J * n
v_j <- v_j + J * n
```

The restitution coefficient is `e = 0.97`. It reverses the relative normal
velocity while reducing its magnitude by 3%; the corresponding normal
collision energy is reduced by `1 - e^2` (about 5.9%). Tangential velocity is
unchanged by the idealized collision.

### Initial bead positions

Choose the starting layout with `initial_distribution`:

- `"uniform"` (default) samples each bead center uniformly over the frame.
- `"gaussian"` chooses one center uniformly within the valid frame area, then
  samples bead centers from an isotropic Gaussian around it. The standard
  deviation is fixed at 10% of the smaller frame dimension.

For either mode, candidates outside the frame or overlapping an already placed
bead are rejected and sampled again. If a bead cannot be placed after 2,000
attempts, generation raises an error instead of silently overlapping beads.

### Pixels, masks, and tracks

Each background pixel is sampled independently from a clipped Gaussian:

```text
background_intensity = clip(Normal(12, 5^2), 0, 255)
```

For a pixel at distance `d` from a bead center, antialiased image coverage is
`a = clip(r + 0.5 - d, 0, 1)`. The rendered intensity blends the noisy
background `I` toward bead intensity 245:

```text
I <- I + (245 - I) * a
```

The ground-truth mask uses the hard circle `d <= r`, independently of the
antialiased image edge. Its label is the bead's stable ID (starting at 1), with
0 reserved for background. Tracks store the subpixel bead centers as
`[track_id, frame, y, x]`. Motion and image noise use separate random-number
streams, so changing frame rendering does not change the simulated paths for a
fixed seed.

## Generate a video

Run this from the repository root (or another location where the repository is
on Python's import path):

```python
from sim_beads import generate_bead_video

outputs = generate_bead_video(
    frame_size=(256, 256),  # (height, width), in pixels
    video_length=120,       # number of frames
    num_beads=12,
    bead_size=8,            # bead diameter, in pixels
    average_speed=2.0,      # pixels per frame
    individual_speeds=True, # different target speed for each bead
    speed_variability=0.5,  # target range: 0.5x to 1.5x average_speed
    initial_distribution="uniform",  # choose "uniform" or "gaussian"
    output_dir="outputs/bead_run_01",
    output_format="mp4",    # choose "mp4" or "tiff"
    fps=20,                 # used for MP4 output
    seed=7,                 # optional; repeatable when set
)

print(outputs)
```

Set `output_format="tiff"` to write one TIFF image per frame instead. The
function returns a dictionary of `Path` objects:

- MP4 output: `outputs["video"]` points to `video.mp4`.
- TIFF output: `outputs["frames"]` points to a `frames/` directory containing
  numbered `.tif` files.
- Both formats: `outputs["segmentation"]` points to `segmentation.npz`, and
  `outputs["tracks"]` points to `tracks.npy`.

The output directory is created when needed. To avoid silently replacing
existing data, generation fails with `FileExistsError` if the selected video
output or either annotation file already exists. Choose a new or empty output
directory for each run.

## Read the annotations

The compressed segmentation archive contains an integer array named `masks`.
Its shape is `(video_length, height, width)`. Each frame is an instance mask:
zero is background, and each bead has a positive integer label that stays the
same in every frame.

The NumPy tracks array has shape `(number_of_beads * video_length, 4)` and uses
Napari's track-row convention: `[track_id, frame, y, x]`.

```python
import numpy as np

with np.load(outputs["segmentation"]) as annotations:
    masks = annotations["masks"]

tracks = np.load(outputs["tracks"])
```

In Napari, these arrays can be added as labels and tracks layers:

```python
viewer.add_labels(masks, name="Bead segmentation")
viewer.add_tracks(tracks, name="Bead tracks")
```

## Requirements

NumPy and `tqdm` are required. TIFF output also requires `tifffile`; MP4 output
requires OpenCV (`opencv-python`). Running the Napari example notebook also
requires `napari` and `byotrack`. These packages are available in the
repository's existing Python environment.
