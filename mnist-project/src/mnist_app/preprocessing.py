"""Canvas-to-MNIST normalization designed for hand-drawn digits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class PreprocessedDigit:
    """A normalized 28x28 digit and auditable geometry metadata."""

    image: np.ndarray
    blank: bool
    foreground_pixels: int
    source_bbox: tuple[int, int, int, int] | None
    resized_shape: tuple[int, int] | None
    shift: tuple[int, int]


def _to_foreground_grayscale(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert RGB/RGBA canvas data to bright-ink-on-dark-background grayscale."""
    if isinstance(image, np.ndarray):
        array = image
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating) and float(np.nanmax(array)) <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        if array.ndim == 2:
            gray = array
        elif array.ndim == 3 and array.shape[2] >= 3:
            # The drawable canvas paints white ink over black. Max RGB retains
            # anti-aliased ink without letting an opaque alpha channel hide it.
            gray = array[:, :, :3].max(axis=2)
        elif array.ndim == 3 and array.shape[2] == 1:
            gray = array[:, :, 0]
        else:
            raise ValueError("image must be a 2D or 3D grayscale/RGB/RGBA array")
    else:
        converted = image.convert("RGB")
        gray = np.asarray(converted, dtype=np.uint8).max(axis=2)

    gray = gray.astype(np.uint8, copy=False)
    if gray.ndim != 2 or min(gray.shape) < 2:
        raise ValueError("image must have at least 2x2 pixels")

    # If a user uploads dark ink on a white page, detect the light border and
    # invert it so the model still receives white ink on black.
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    if float(np.median(border)) > 128 and float(np.percentile(gray, 5)) < 80:
        gray = 255 - gray
    return gray


def _resize_crop(crop: np.ndarray, max_side: int = 20) -> Image.Image:
    """Scale the digit's bounding box so its longest side equals 20 pixels."""
    height, width = crop.shape
    if height >= width:
        new_height = max_side
        new_width = max(1, int(round(width * new_height / height)))
    else:
        new_width = max_side
        new_height = max(1, int(round(height * new_width / width)))
    resized = Image.fromarray(crop, mode="L").resize(
        (new_width, new_height),
        resample=Image.Resampling.LANCZOS,
    )
    return resized


def _paste_centered(resized: Image.Image, target_size: int = 28) -> tuple[np.ndarray, tuple[int, int]]:
    """Paste a resized digit into 28x28 using its center of mass."""
    small = np.asarray(resized, dtype=np.float32)
    mass = float(small.sum())
    if mass > 0:
        yy, xx = np.indices(small.shape, dtype=np.float32)
        center_y = float((yy * small).sum() / mass)
        center_x = float((xx * small).sum() / mass)
    else:
        center_y = (small.shape[0] - 1) / 2
        center_x = (small.shape[1] - 1) / 2

    desired = (target_size - 1) / 2
    offset_y = int(round(desired - center_y))
    offset_x = int(round(desired - center_x))
    output = np.zeros((target_size, target_size), dtype=np.float32)

    for source_y in range(small.shape[0]):
        target_y = source_y + offset_y
        if not 0 <= target_y < target_size:
            continue
        for source_x in range(small.shape[1]):
            target_x = source_x + offset_x
            if 0 <= target_x < target_size:
                output[target_y, target_x] = small[source_y, source_x]
    return output, (offset_y, offset_x)


def preprocess_canvas(
    image: Image.Image | np.ndarray,
    *,
    threshold: int = 24,
    max_side: int = 20,
    smoothing: bool = True,
) -> PreprocessedDigit:
    """Normalize a large freehand canvas into a centered MNIST-style tensor.

    The transformation mirrors the canonical MNIST construction:
    crop ink, preserve aspect ratio, fit within 20x20, then center by mass in
    a 28x28 field. This removes the position and size shortcuts a classifier
    would otherwise see in a 150-320 px drawing canvas.
    """
    gray = _to_foreground_grayscale(image)
    ys, xs = np.where(gray > threshold)
    if len(xs) == 0:
        return PreprocessedDigit(
            image=np.zeros((28, 28), dtype=np.float32),
            blank=True,
            foreground_pixels=0,
            source_bbox=None,
            resized_shape=None,
            shift=(0, 0),
        )

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    crop = gray[y_min : y_max + 1, x_min : x_max + 1]
    crop_image = Image.fromarray(crop, mode="L")
    if smoothing:
        # A tiny blur reduces browser antialiasing jaggedness without erasing
        # thin strokes after resize.
        crop_image = crop_image.filter(ImageFilter.GaussianBlur(radius=0.35))
    resized = _resize_crop(np.asarray(crop_image), max_side=max_side)
    normalized, shift = _paste_centered(resized)

    maximum = float(normalized.max())
    if maximum > 0:
        normalized /= maximum
    return PreprocessedDigit(
        image=normalized.astype(np.float32),
        blank=False,
        foreground_pixels=int(len(xs)),
        source_bbox=(x_min, y_min, x_max + 1, y_max + 1),
        resized_shape=(resized.height, resized.width),
        shift=shift,
    )


def preview_28(image: np.ndarray, size: int = 280) -> np.ndarray:
    """Upscale a normalized digit for clear display and testing."""
    gray = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return np.asarray(
        Image.fromarray(gray, mode="L").resize(
            (size, size),
            resample=Image.Resampling.NEAREST,
        )
    )
