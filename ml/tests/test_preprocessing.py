# Tests on made-up images: they run on any PC, no dataset needed
import math

import cv2
import numpy as np
import pytest
import torch

from preprocessing import (CONFIG, augment, denormalise, load_image, load_mask, preprocess, preprocess_mask)


def noise(h=300, w=300):
    return np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)


def write(path, image):
    cv2.imencode(".png", image)[1].tofile(path)
    return path


@pytest.mark.parametrize("h, w", [(1024, 1024), (100, 100), (256, 256), (480, 640), (641, 479)])
def test_output_shape_type_and_range(h, w):
    out = preprocess(noise(h, w))
    assert out.shape == (3, 224, 224) and out.dtype == torch.float32
    # Limits of (value - mean) / std for values 0-1
    assert torch.isfinite(out).all() and out.min() >= -2.2 and out.max() <= 2.7


def test_normalisation_values():
    out = preprocess(np.full((300, 300, 3), 255, np.uint8))
    expected = [(1 - m) / s for m, s in zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    assert out[:, 0, 0].tolist() == pytest.approx(expected, abs=1e-5)


def test_red_stays_red(tmp_path):
    bgr = np.zeros((300, 300, 3), np.uint8)
    bgr[:, :, 2] = 255  # OpenCV order is blue, green, red
    rgb = load_image(write(tmp_path / "red.png", bgr))
    assert rgb[0, 0].tolist() == [255, 0, 0]
    assert denormalise(preprocess(rgb))[0, 0] == pytest.approx([1, 0, 0], abs=1e-5)


def test_grayscale_gives_three_equal_channels(tmp_path):
    gray = noise()[:, :, 0]
    rgb = load_image(write(tmp_path / "gray.png", gray))
    assert rgb.shape == (300, 300, 3)
    assert all((rgb[:, :, c] == gray).all() for c in range(3))


def test_non_ascii_path(tmp_path):
    assert (load_image(write(tmp_path / "Seán é.png", noise())) == noise()[:, :, ::-1]).all()


def test_wide_frame_is_not_squashed():
    frame = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(frame, (320, 240), 100, (255, 255, 255), -1)
    ys, xs = np.nonzero(denormalise(preprocess(frame))[:, :, 0] > 0.5)
    width, height = np.ptp(xs) + 1, np.ptp(ys) + 1
    assert abs(width - height) <= 1  # still a circle
    assert width == pytest.approx(201 * 256 / 480, abs=1.5)
    assert xs.mean() == pytest.approx(111.5, abs=1) and ys.mean() == pytest.approx(111.5, abs=1)


@pytest.mark.parametrize("bad", [
    None,
    [[1, 2, 3]],
    noise().astype(np.float32),
    noise()[:, :, 0],
    np.zeros((300, 300, 4), np.uint8),
    np.zeros((3, 300, 300), np.uint8),
    np.zeros((0, 300, 3), np.uint8),
])
def test_bad_input_raises(bad):
    with pytest.raises(ValueError, match="Expected"):
        preprocess(bad)


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_unreadable_file_raises(tmp_path, content):
    path = tmp_path / "broken.png"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="broken.png"):
        load_image(path)


def test_file_and_camera_array_give_identical_tensor(tmp_path):
    rgb = noise(480, 640)
    from_file = preprocess(load_image(write(tmp_path / "a.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))))
    rgb.flags.writeable = False  # ROS image buffers can be read-only
    assert torch.equal(from_file, preprocess(rgb))


def test_mask_lines_up_with_image(tmp_path):
    image = np.zeros((1024, 1024), np.uint8)
    image[300:500, 620:700] = 255
    path = write(tmp_path / "square.png", image)
    seen = torch.from_numpy(denormalise(preprocess(load_image(path)))[:, :, 0] > 0.5)
    mask = preprocess_mask(load_mask(path))
    assert mask.shape == (1, 224, 224) and mask.dtype == torch.uint8
    assert torch.equal(mask[0].bool(), seen)
    # Scale 1/4, then 16 pixels cropped off each side
    ys, xs = np.nonzero(mask[0].numpy())
    assert (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) == (59, 109, 139, 159)


@pytest.mark.parametrize("size", [100, 256, 900, 1000])
def test_mask_is_only_0_and_1(tmp_path, size):
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), size // 5, 255, -1)
    out = preprocess_mask(load_mask(write(tmp_path / "m.png", mask)))
    assert out.unique().tolist() == [0, 1]


def test_augmentation_is_random_but_repeatable():
    rgb = noise()
    torch.manual_seed(1)
    first, second = augment(rgb), augment(rgb)
    torch.manual_seed(1)
    assert (augment(rgb) == first).all()
    assert (first != second).any()
    assert first.shape == rgb.shape and first.dtype == np.uint8
    assert (rgb == noise()).all()  # the input image is not changed


def test_augmentation_keeps_a_plain_image_plain():
    # Black corners or number overflow would show up here as large jumps
    torch.manual_seed(0)
    for level in (0, 128, 255):
        for _ in range(20):
            out = augment(np.full((300, 300, 3), level, np.uint8))
            assert out.min() == out.max() and abs(int(out[0, 0, 0]) - level) <= 27


def test_rotation_filled_corners_are_cropped_away():
    angle = math.radians(CONFIG["augmentation"]["rotation_degrees"])
    # Furthest a corner of the crop reaches when turned, against the edge of the resized image
    assert CONFIG["crop"] / 2 * (math.cos(angle) + math.sin(angle)) <= CONFIG["resize"] / 2
