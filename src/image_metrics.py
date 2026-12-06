"""Image metrics compatible with the original PhysWorld evaluation."""

import math
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


# Gaussian-window SSIM follows the Inria Graphdeco Gaussian Splatting evaluator.
def ssim(a, b):
    size = 11
    channels = a.shape[1]
    gaussian = torch.tensor(
        [math.exp(-((x - size // 2) ** 2) / (2 * 1.5 ** 2)) for x in range(size)],
        dtype=torch.float32,
    )
    gaussian = (gaussian / gaussian.sum()).unsqueeze(1)
    window = (gaussian @ gaussian.t()).expand(channels, 1, size, size).contiguous().to(a)

    def blur(x):
        return F.conv2d(x, window, padding=size // 2, groups=channels)

    mu_a, mu_b = blur(a), blur(b)
    mu_a_sq, mu_b_sq, mu_ab = mu_a.pow(2), mu_b.pow(2), mu_a * mu_b
    var_a, var_b, cov = blur(a * a) - mu_a_sq, blur(b * b) - mu_b_sq, blur(a * b) - mu_ab
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_ab + c1) * (2 * cov + c2)) /
            ((mu_a_sq + mu_b_sq + c1) * (var_a + var_b + c2))).mean()


class AlexNetLPIPS(nn.Module):
    """LPIPS v0.1 with the normalization used by the original lpipsPyTorch evaluator."""

    def __init__(self):
        super().__init__()
        from torchvision.models import AlexNet_Weights, alexnet

        self.features = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).features
        self.target_layers = (2, 5, 8, 10, 12)
        self.register_buffer("mean", torch.tensor([-.030, -.088, -.188])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.458, .448, .450])[None, :, None, None])
        weights = torch.hub.load_state_dict_from_url(
            "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/alex.pth",
            file_name="lpips-v0.1-alex-df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0.pth",
            check_hash=True,
            map_location="cpu",
            weights_only=True,
        )
        self.linear = nn.ModuleList(
            nn.Conv2d(channels, 1, 1, bias=False) for channels in (64, 192, 384, 256, 256)
        )
        for i, layer in enumerate(self.linear):
            layer.load_state_dict({"weight": weights[f"lin{i}.model.1.weight"]})

    def _features(self, image):
        image = (image - self.mean) / self.std
        features = []
        for i, layer in enumerate(self.features, 1):
            image = layer(image)
            if i in self.target_layers:
                norm = torch.sqrt(torch.sum(image ** 2, dim=1, keepdim=True))
                features.append(image / (norm + 1e-10))
            if i == self.target_layers[-1]:
                break
        return features

    def forward(self, a, b):
        values = [
            layer((fa - fb) ** 2).mean((2, 3), True)
            for fa, fb, layer in zip(self._features(a), self._features(b), self.linear)
        ]
        return torch.sum(torch.cat(values, 0), 0, True)


@lru_cache(maxsize=None)
def load_lpips(device):
    return AlexNetLPIPS().to(device).eval().requires_grad_(False)
