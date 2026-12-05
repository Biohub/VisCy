import pytest
import torch

from viscy_transforms._zoom import BatchedZoom, BatchedZoomd


def test_batched_zoom():
    """Test BatchedZoom transform."""
    batch_size = 2
    channels = 3
    depth, height, width = 8, 16, 16
    data = torch.rand(batch_size, channels, depth, height, width)

    transform = BatchedZoom(scale_factor=0.5, mode="area")
    result = transform(data)

    expected_shape = (batch_size, channels, depth // 2, height // 2, width // 2)
    assert result.shape == expected_shape
    assert torch.allclose(result.mean(), data.mean(), rtol=1e-3)


def test_batched_zoomd():
    """Test BatchedZoomd dictionary transform."""
    batch_size = 2
    channels = 1
    depth, height, width = 4, 8, 8
    data = {
        "image": torch.rand(batch_size, channels, depth, height, width),
        "label": torch.rand(batch_size, channels, depth, height, width),
    }

    transform = BatchedZoomd(keys=["image", "label"], scale_factor=2.0, mode="nearest")
    result = transform(data)

    expected_shape = (batch_size, channels, depth * 2, height * 2, width * 2)
    assert result["image"].shape == expected_shape
    assert result["label"].shape == expected_shape


def test_batched_zoomd_exact_size_avoids_scale_rounding():
    """Explicit size must avoid PyTorch scale-factor flooring (154 -> 159)."""
    data = {"image": torch.rand(1, 1, 1, 154, 154)}
    transform = BatchedZoomd(
        keys=["image"],
        scale_factor=None,
        size=(1, 160, 160),
        mode="nearest-exact",
    )

    result = transform(data)

    assert result["image"].shape == (1, 1, 1, 160, 160)


def test_batched_zoom_roundtrip():
    """Test roundtrip zoom (2x then 0.5x) returns close to original."""
    batch_size = 4
    channels = 3
    depth, height, width = 4, 8, 8
    data = torch.rand(batch_size, channels, depth, height, width)

    zoom_in = BatchedZoom(scale_factor=2.0, mode="nearest")
    zoom_out = BatchedZoom(scale_factor=0.5, mode="nearest")

    zoomed_in = zoom_in(data)
    zoomed_out = zoom_out(zoomed_in)

    assert torch.all(data == zoomed_out)


def test_batched_zoom_size_only_construction():
    """``size`` alone is enough; ``scale_factor`` defaults to ``None``."""
    img = torch.rand(2, 1, 4, 10, 10)
    assert BatchedZoom(size=(4, 16, 16), mode="nearest-exact")(img).shape == (2, 1, 4, 16, 16)
    out = BatchedZoomd(keys=["image"], size=(4, 16, 16), mode="nearest-exact")({"image": img})
    assert out["image"].shape == (2, 1, 4, 16, 16)


@pytest.mark.parametrize("mode", ["nearest", "nearest-exact"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16, torch.int32])
def test_batched_zoom_nearest_integer_input(mode, dtype):
    """Nearest modes resample integer tensors exactly and keep their dtype."""
    values = torch.arange(2 * 4 * 6 * 10, dtype=torch.int64).reshape(1, 2, 4, 6, 10)
    if dtype is torch.int32:
        values = values + 2**30
    img = (values % 256 if dtype is torch.uint8 else values).to(dtype)
    zoom = BatchedZoom(size=(4, 3, 5), mode=mode)
    result = zoom(img)
    assert result.dtype == dtype
    expected = torch.nn.functional.interpolate(img.to(torch.float64), size=(4, 3, 5), mode=mode)
    assert torch.equal(result.to(torch.float64), expected)


def test_batched_zoom_float_input_unchanged():
    """Float inputs go straight to interpolate, bit for bit, in their own dtype."""
    for dtype in (torch.float16, torch.float32, torch.float64):
        img = torch.rand(2, 1, 4, 10, 10).to(dtype)
        result = BatchedZoom(size=(4, 7, 7), mode="nearest-exact")(img)
        assert result.dtype == dtype
        assert torch.equal(result, torch.nn.functional.interpolate(img, size=(4, 7, 7), mode="nearest-exact"))
