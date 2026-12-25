import numpy as np
from PIL import Image, ImageDraw

from src.mnist_app.preprocessing import preprocess_canvas, preview_28


def test_blank_canvas_is_reported_and_zeroed():
    result = preprocess_canvas(np.zeros((200, 200, 3), dtype=np.uint8))

    assert result.blank is True
    assert result.foreground_pixels == 0
    assert result.image.shape == (28, 28)
    assert result.image.sum() == 0


def test_large_off_center_digit_is_cropped_and_mass_centered():
    canvas = Image.new("RGB", (360, 360), "black")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((235, 85, 275, 245), fill="white")
    draw.rectangle((175, 120, 290, 160), fill="white")

    result = preprocess_canvas(canvas)
    ys, xs = np.where(result.image > 0.1)
    mass = result.image.sum()
    yy, xx = np.indices((28, 28), dtype=float)
    center_y = float((yy * result.image).sum() / mass)
    center_x = float((xx * result.image).sum() / mass)

    assert result.blank is False
    assert result.image.shape == (28, 28)
    assert result.image.min() >= 0 and result.image.max() <= 1
    assert xs.min() >= 3 and xs.max() <= 24
    assert ys.min() >= 3 and ys.max() <= 24
    assert abs(center_x - 13.5) < 2.0
    assert abs(center_y - 13.5) < 2.0
    assert max(result.resized_shape) == 20


def test_black_on_white_page_is_automatically_inverted():
    image = np.full((180, 180), 255, dtype=np.uint8)
    image[60:120, 80:100] = 0

    result = preprocess_canvas(image)

    assert result.blank is False
    assert result.image.mean() > 0
    assert preview_28(result.image).shape == (280, 280)
