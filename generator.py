"""Generate noisy grayscale videos and ground-truth annotations for moving beads."""

from __future__ import annotations

import math
from numbers import Integral, Real
from pathlib import Path
from typing import Literal

import numpy as np
from tqdm import tqdm

OutputFormat = Literal["mp4", "tiff"]


def generate_bead_video(
    frame_size: tuple[int, int],
    video_length: int,
    num_beads: int,
    bead_size: float,
    average_speed: float,
    output_dir: str | Path,
    output_format: OutputFormat = "mp4",
    *,
    individual_speeds: bool = False,
    speed_variability: float = 0.5,
    initial_distribution: Literal["uniform", "gaussian"] = "uniform",
    fps: float = 20.0,
    seed: int | None = None,
) -> dict[str, Path]:
    """Generate a 2D bead movie with instance masks and Napari tracks.

    Args:
        frame_size: Frame dimensions as ``(height, width)`` in pixels.
        video_length: Number of frames to generate.
        num_beads: Number of beads, each assigned an ID from 1 to this value.
        bead_size: Bead diameter in pixels.
        average_speed: Target bead speed in pixels per frame.
        output_dir: Directory in which all video and annotation outputs are saved.
        output_format: Save the video as an ``"mp4"`` file or a ``"tiff"`` frame
            sequence. The annotations are saved for either format.
        individual_speeds: If true, independently sample each bead's target
            speed around ``average_speed``. The sampling range is controlled
            by ``speed_variability``. If false, every bead uses
            ``average_speed`` as its target.
        speed_variability: Fractional half-range for per-bead target speeds
            when ``individual_speeds`` is true. For example, ``0.5`` samples
            targets from ``0.5 * average_speed`` to ``1.5 * average_speed``.
            Must be between 0 and 1.
        initial_distribution: ``"uniform"`` samples bead centers across the
            frame. ``"gaussian"`` groups them around one random center with a
            standard deviation equal to 10% of the smaller frame dimension.
        fps: Frame rate used when writing an MP4.
        seed: Optional random seed for repeatable motion and image noise.

    Returns:
        Paths to the video (or TIFF frame directory), segmentation NPZ, and
        Napari tracks NPY. The ``"video"`` key is used for MP4 and the
        ``"frames"`` key for a TIFF sequence.

    The segmentation archive contains an integer array named ``masks`` with
    shape ``(video_length, height, width)``. Zero is background and each bead's
    positive integer ID is stable across all frames. The tracks array has one
    row per bead per frame, in Napari's ``[track_id, frame, y, x]`` format.
    """
    height, width = _validate_inputs(
        frame_size=frame_size,
        video_length=video_length,
        num_beads=num_beads,
        bead_size=bead_size,
        average_speed=average_speed,
        output_format=output_format,
        individual_speeds=individual_speeds,
        speed_variability=speed_variability,
        initial_distribution=initial_distribution,
        fps=fps,
        seed=seed,
    )

    output_directory = Path(output_dir).expanduser()
    output_directory.mkdir(parents=True, exist_ok=True)
    segmentation_path = output_directory / "segmentation.npz"
    tracks_path = output_directory / "tracks.npy"
    video_path = output_directory / "video.mp4"
    frames_directory = output_directory / "frames"
    selected_video_path = video_path if output_format == "mp4" else frames_directory
    _ensure_output_paths_are_available(
        segmentation_path, tracks_path, selected_video_path
    )

    radius = bead_size / 2.0
    mask_dtype = np.dtype(
        np.uint16 if num_beads <= np.iinfo(np.uint16).max else np.uint32
    )
    masks = np.zeros((video_length, height, width), dtype=mask_dtype)
    positions_by_frame = np.empty((video_length, num_beads, 2), dtype=np.float64)
    video_frames: list[np.ndarray] = []

    # Separate random streams make image noise independent of bead motion.
    motion_seed, image_seed = np.random.SeedSequence(seed).spawn(2)
    motion_rng = np.random.default_rng(motion_seed)
    image_rng = np.random.default_rng(image_seed)

    positions = _initialize_positions(
        height=height,
        width=width,
        radius=radius,
        num_beads=num_beads,
        initial_distribution=initial_distribution,
        rng=motion_rng,
    )
    angles = motion_rng.uniform(0.0, 2.0 * math.pi, size=num_beads)
    angular_velocities = np.zeros(num_beads, dtype=np.float64)
    if individual_speeds:
        minimum_speed = average_speed * (1.0 - speed_variability)
        maximum_speed = average_speed * (1.0 + speed_variability)
        target_speeds = motion_rng.uniform(
            minimum_speed, maximum_speed, size=num_beads
        )
    else:
        target_speeds = np.full(num_beads, average_speed, dtype=np.float64)
    speeds = target_speeds.copy()
    velocities = _velocities_from_polar(speeds, angles)

    # Render each frame, then advance the bead state for the next frame.
    for frame_index in tqdm(range(video_length), desc="Generating video"):
        positions_by_frame[frame_index] = positions
        frame, masks[frame_index] = _render_frame(
            height=height,
            width=width,
            positions=positions,
            radius=radius,
            rng=image_rng,
            mask_dtype=mask_dtype,
        )
        if output_format == "tiff":
            _save_tiff_frame(output_directory, frame_index, frame)
        else:
            video_frames.append(frame)

        if frame_index + 1 == video_length:
            continue

        # A damped random angular acceleration and speed perturbation make
        # paths wander smoothly instead of changing direction abruptly.
        angular_velocities = (
            0.9 * angular_velocities
            + motion_rng.normal(0.0, 0.035, size=num_beads)
        )
        angles += angular_velocities
        if average_speed > 0.0:
            speeds = np.clip(
                0.97 * speeds
                + 0.03 * target_speeds
                + motion_rng.normal(0.0, 0.02 * target_speeds, size=num_beads),
                0.1 * target_speeds,
                1.8 * target_speeds,
            )
        velocities = _velocities_from_polar(speeds, angles)

        # Small substeps prevent fast beads from passing through one another
        # between collision checks.
        max_step = max(radius * 0.5, 0.5)
        substeps = max(1, math.ceil(float(np.max(speeds, initial=0.0)) / max_step))
        for _ in range(substeps):
            _advance_and_collide(
                positions=positions,
                velocities=velocities,
                time_step=1.0 / substeps,
                radius=radius,
                height=height,
                width=width,
                rng=motion_rng,
            )
        # Carry collision impulses into later frames while allowing the smooth
        # random walk to gradually change the resulting direction and speed.
        angles = np.arctan2(velocities[:, 1], velocities[:, 0])
        speeds = np.linalg.norm(velocities, axis=1)

    # The coordinate order is deliberately (y, x), as expected by Napari.
    tracks = np.empty((video_length * num_beads, 4), dtype=np.float32)
    if num_beads:
        tracks[:, 0] = np.tile(np.arange(1, num_beads + 1), video_length)
        tracks[:, 1] = np.repeat(np.arange(video_length), num_beads)
        tracks[:, 2] = positions_by_frame[:, :, 1].reshape(-1)
        tracks[:, 3] = positions_by_frame[:, :, 0].reshape(-1)

    np.savez_compressed(segmentation_path, masks=masks)
    np.save(tracks_path, tracks)

    outputs = {
        "segmentation": segmentation_path,
        "tracks": tracks_path,
    }
    if output_format == "mp4":
        _save_mp4(video_path, video_frames, fps)
        outputs["video"] = video_path
    else:
        outputs["frames"] = frames_directory

    return outputs


def _validate_inputs(
    *,
    frame_size: tuple[int, int],
    video_length: int,
    num_beads: int,
    bead_size: float,
    average_speed: float,
    output_format: str,
    individual_speeds: bool,
    speed_variability: float,
    initial_distribution: str,
    fps: float,
    seed: int | None,
) -> tuple[int, int]:
    """Reject invalid inputs before creating output files."""
    try:
        dimensions = tuple(frame_size)
    except TypeError as error:
        raise ValueError("frame_size must be (height, width).") from error
    if len(dimensions) != 2:
        raise ValueError("frame_size must be (height, width).")
    height, width = dimensions
    if any(not isinstance(value, Integral) or isinstance(value, bool) for value in (height, width)):
        raise ValueError("frame_size dimensions must be positive integers.")
    if height <= 0 or width <= 0:
        raise ValueError("frame_size dimensions must be positive integers.")
    if not isinstance(video_length, Integral) or isinstance(video_length, bool):
        raise ValueError("video_length must be a positive integer.")
    if video_length <= 0:
        raise ValueError("video_length must be a positive integer.")
    if not isinstance(num_beads, Integral) or isinstance(num_beads, bool):
        raise ValueError("num_beads must be a non-negative integer.")
    if num_beads < 0 or num_beads > np.iinfo(np.uint32).max:
        raise ValueError("num_beads must fit in the supported positive mask labels.")
    if not _is_finite_number(bead_size) or bead_size <= 0:
        raise ValueError("bead_size must be a finite positive diameter in pixels.")
    if bead_size > min(height, width):
        raise ValueError("bead_size must fit inside the frame.")
    if not _is_finite_number(average_speed) or average_speed < 0:
        raise ValueError("average_speed must be finite and non-negative.")
    if not isinstance(individual_speeds, bool):
        raise ValueError("individual_speeds must be a boolean.")
    if (
        not _is_finite_number(speed_variability)
        or speed_variability < 0.0
        or speed_variability > 1.0
    ):
        raise ValueError("speed_variability must be between 0 and 1.")
    if initial_distribution not in {"uniform", "gaussian"}:
        raise ValueError("initial_distribution must be 'uniform' or 'gaussian'.")
    if output_format not in {"mp4", "tiff"}:
        raise ValueError("output_format must be either 'mp4' or 'tiff'.")
    if not _is_finite_number(fps) or fps <= 0:
        raise ValueError("fps must be a finite positive number.")
    if seed is not None and (
        not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer or None.")
    return int(height), int(width)


def _is_finite_number(value: object) -> bool:
    """Return whether a non-boolean real number is finite."""
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _ensure_output_paths_are_available(*paths: Path) -> None:
    """Avoid silently replacing existing generated files."""
    existing_paths = [path for path in paths if path.exists()]
    if existing_paths:
        names = ", ".join(str(path) for path in existing_paths)
        raise FileExistsError(f"Output already exists: {names}")


def _initialize_positions(
    *,
    height: int,
    width: int,
    radius: float,
    num_beads: int,
    initial_distribution: Literal["uniform", "gaussian"],
    rng: np.random.Generator,
) -> np.ndarray:
    """Place non-overlapping beads using the selected initial distribution."""
    positions = np.empty((num_beads, 2), dtype=np.float64)
    min_distance_squared = (2.0 * radius) ** 2
    cluster_center = None
    if initial_distribution == "gaussian":
        cluster_center = np.array(
            [
                rng.uniform(radius, width - radius),
                rng.uniform(radius, height - radius),
            ]
        )
    cluster_standard_deviation = 0.1 * min(height, width)

    for bead_index in range(num_beads):
        for _ in range(2_000):
            if cluster_center is None:
                candidate = np.array(
                    [
                        rng.uniform(radius, width - radius),
                        rng.uniform(radius, height - radius),
                    ]
                )
            else:
                candidate = rng.normal(
                    loc=cluster_center,
                    scale=cluster_standard_deviation,
                    size=2,
                )
                if width == 2.0 * radius:
                    candidate[0] = radius
                if height == 2.0 * radius:
                    candidate[1] = radius
                if not (
                    radius <= candidate[0] <= width - radius
                    and radius <= candidate[1] <= height - radius
                ):
                    continue

            if bead_index == 0 or np.all(
                np.sum((positions[:bead_index] - candidate) ** 2, axis=1)
                >= min_distance_squared
            ):
                positions[bead_index] = candidate
                break
        else:
            raise ValueError(
                "Could not place all beads without overlap using the selected "
                "initial_distribution. Reduce num_beads or bead_size, increase "
                "frame_size, or try a different initial_distribution."
            )
    return positions


def _velocities_from_polar(speeds: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Convert speed and direction into (x, y) velocity components."""
    return np.column_stack((speeds * np.cos(angles), speeds * np.sin(angles)))


def _advance_and_collide(
    *,
    positions: np.ndarray,
    velocities: np.ndarray,
    time_step: float,
    radius: float,
    height: int,
    width: int,
    rng: np.random.Generator,
) -> None:
    """Advance one substep, reflect at the frame edges, and resolve impacts."""
    _reflect_at_boundaries(
        positions, velocities, radius, height, width, time_step
    )
    _resolve_collisions(positions, velocities, radius, rng)
    _keep_inside_frame(positions, velocities, radius, height, width)


def _reflect_at_boundaries(
    positions: np.ndarray,
    velocities: np.ndarray,
    radius: float,
    height: int,
    width: int,
    time_step: float,
) -> None:
    """Advance bead centers and reflect them at rectangular frame boundaries."""
    _reflect_axis(
        positions[:, 0], velocities[:, 0], radius, width - radius, time_step
    )
    _reflect_axis(
        positions[:, 1], velocities[:, 1], radius, height - radius, time_step
    )


def _reflect_axis(
    coordinates: np.ndarray,
    speeds: np.ndarray,
    lower_bound: float,
    upper_bound: float,
    time_step: float,
) -> None:
    """Advance within an interval, folding any wall crossings and flipping speed."""
    span = upper_bound - lower_bound
    if span <= 0.0:
        coordinates.fill(lower_bound)
        speeds.fill(0.0)
        return

    for index in range(len(coordinates)):
        speed = speeds[index]
        # Unfold the current position according to its direction. Advancing
        # this coordinate by |speed| allows any number of wall bounces.
        offset = coordinates[index] - lower_bound
        unfolded = offset if speed >= 0.0 else 2.0 * span - offset
        phase = (unfolded + abs(speed) * time_step) % (2.0 * span)
        if phase <= span:
            coordinates[index] = lower_bound + phase
            direction = 1.0
        else:
            coordinates[index] = lower_bound + 2.0 * span - phase
            direction = -1.0
        speeds[index] = abs(speed) * direction


def _resolve_collisions(
    positions: np.ndarray,
    velocities: np.ndarray,
    radius: float,
    rng: np.random.Generator,
) -> None:
    """Separate overlapping circles and apply near-elastic equal-mass impacts."""
    restitution = 0.97
    minimum_distance = 2.0 * radius

    # Multiple passes help settle small overlaps created by neighboring
    # simultaneous collisions without requiring a heavyweight physics engine.
    for _ in range(3):
        collision_found = False
        for first in range(len(positions)):
            for second in range(first + 1, len(positions)):
                separation = positions[second] - positions[first]
                distance = float(np.linalg.norm(separation))
                if distance >= minimum_distance:
                    continue

                collision_found = True
                if distance < 1e-12:
                    angle = rng.uniform(0.0, 2.0 * math.pi)
                    normal = np.array([math.cos(angle), math.sin(angle)])
                    distance = 0.0
                else:
                    normal = separation / distance

                # Correct positional overlap before changing velocities.
                overlap = minimum_distance - distance
                positions[first] -= 0.5 * overlap * normal
                positions[second] += 0.5 * overlap * normal

                # Only approaching beads receive an impact impulse. Restitution
                # slightly below one removes a small amount of collision speed.
                relative_normal_speed = float(
                    np.dot(velocities[second] - velocities[first], normal)
                )
                if relative_normal_speed < 0.0:
                    impulse = -0.5 * (1.0 + restitution) * relative_normal_speed
                    velocities[first] -= impulse * normal
                    velocities[second] += impulse * normal
        if not collision_found:
            break


def _keep_inside_frame(
    positions: np.ndarray,
    velocities: np.ndarray,
    radius: float,
    height: int,
    width: int,
) -> None:
    """Repair small boundary overshoots caused by collision separation."""
    for coordinates, speeds, upper_bound in (
        (positions[:, 0], velocities[:, 0], width - radius),
        (positions[:, 1], velocities[:, 1], height - radius),
    ):
        if upper_bound <= radius:
            coordinates.fill(radius)
            speeds.fill(0.0)
            continue
        below = coordinates < radius
        coordinates[below] = 2.0 * radius - coordinates[below]
        speeds[below] = np.abs(speeds[below])
        above = coordinates > upper_bound
        coordinates[above] = 2.0 * upper_bound - coordinates[above]
        speeds[above] = -np.abs(speeds[above])
        np.clip(coordinates, radius, upper_bound, out=coordinates)


def _render_frame(
    *,
    height: int,
    width: int,
    positions: np.ndarray,
    radius: float,
    rng: np.random.Generator,
    mask_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw antialiased white beads over a noisy dark grayscale background."""
    frame = np.clip(
        rng.normal(loc=12.0, scale=5.0, size=(height, width)), 0.0, 255.0
    ).astype(np.uint8)
    mask = np.zeros((height, width), dtype=mask_dtype)

    for bead_index, (center_x, center_y) in enumerate(positions):
        # Limit the pixel calculations to a small crop around this bead.
        left = max(0, int(math.floor(center_x - radius - 1.0)))
        right = min(width, int(math.ceil(center_x + radius + 1.0)) + 1)
        top = max(0, int(math.floor(center_y - radius - 1.0)))
        bottom = min(height, int(math.ceil(center_y + radius + 1.0)) + 1)
        y_grid, x_grid = np.ogrid[top:bottom, left:right]
        distance = np.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)

        # Fractional edge coverage gives small circles a smooth appearance.
        coverage = np.clip(radius + 0.5 - distance, 0.0, 1.0)
        crop = frame[top:bottom, left:right].astype(np.float32)
        crop += (245.0 - crop) * coverage
        frame[top:bottom, left:right] = np.clip(crop, 0.0, 255.0).astype(np.uint8)

        bead_pixels = distance <= radius
        mask[top:bottom, left:right][bead_pixels] = bead_index + 1

    return frame, mask


def _save_tiff_frame(output_directory: Path, frame_index: int, frame: np.ndarray) -> None:
    """Write one grayscale TIFF frame into the output frame sequence."""
    import tifffile

    frames_directory = output_directory / "frames"
    frames_directory.mkdir(exist_ok=True)
    tifffile.imwrite(frames_directory / f"{frame_index:05d}.tif", frame)


def _save_mp4(video_path: Path, frames: list[np.ndarray], fps: float) -> None:
    """Encode grayscale frames into an MP4, reporting codec failures clearly."""
    try:
        import cv2
    except ImportError as error:
        raise ImportError(
            "MP4 output requires OpenCV. Install opencv-python or choose "
            "output_format='tiff'."
        ) from error

    height, width = frames[0].shape
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
        isColor=True,
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open an MP4 writer for {video_path}.")

    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
