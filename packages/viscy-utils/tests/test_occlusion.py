import torch

from viscy_utils.visualization.occlusion import occlusion_saliency


def test_occlusion_includes_the_last_row_and_column():
    image = torch.arange(1, 73, dtype=torch.float32).reshape(1, 1, 8, 9)
    scores = occlusion_saliency(image, lambda x: x.sum(dim=(2, 3)), occ_size=3, stride=4, batch_size=2)
    expected = torch.stack([image[..., y : y + 3, x : x + 3].sum() for y in [0, 4, 5] for x in [0, 4, 6]])
    torch.testing.assert_close(scores, expected.reshape(1, 3, 3))
