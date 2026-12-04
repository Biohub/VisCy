import pytest
import torch

from viscy_utils.visualization import occlusion
from viscy_utils.visualization.occlusion import occlusion_saliency, saliency_to_rgb


def test_occlusion_includes_the_last_row_and_column():
    image = torch.arange(1, 73, dtype=torch.float32).reshape(1, 1, 8, 9)
    scores = occlusion_saliency(image, lambda x: x.sum(dim=(2, 3)), occ_size=3, stride=4, batch_size=2)
    expected = torch.stack([image[..., y : y + 3, x : x + 3].sum() for y in [0, 4, 5] for x in [0, 4, 6]])
    torch.testing.assert_close(scores, expected.reshape(1, 3, 3))


@pytest.mark.parametrize("cmap", ["magma", "icefire", "light:#5A9"])
def test_saliency_to_rgb_matplotlib_and_seaborn_colormaps(cmap):
    """``magma`` is matplotlib's; ``icefire`` is registered by seaborn; ``light:`` needs the seaborn fallback."""
    if cmap != "magma":
        # seaborn is optional for viscy-utils and absent from its CI environment.
        pytest.importorskip("seaborn")
    rgb = saliency_to_rgb(torch.linspace(-1, 1, 2 * 4 * 5).reshape(2, 4, 5), cmap=cmap, clip_value=1.0)
    assert rgb.shape == (2, 3, 4, 5)
    assert rgb.min() >= 0 and rgb.max() <= 1


def test_saliency_to_rgb_seaborn_palette_without_seaborn_raises(monkeypatch):
    monkeypatch.setattr(occlusion, "sns", None)
    with pytest.raises(ImportError, match="pip install seaborn"):
        saliency_to_rgb(torch.zeros(1, 4, 5), cmap="light:#5A9")
    assert saliency_to_rgb(torch.zeros(1, 4, 5), cmap="magma").shape == (1, 3, 4, 5)
