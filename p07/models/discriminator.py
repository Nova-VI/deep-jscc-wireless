"""70x70 PatchGAN discriminator (Isola et al. 2017), used by the optional adversarial loss."""

from torch import nn


class PatchGAN(nn.Module):
    def __init__(self, width: int = 64):
        super().__init__()

        def block(cin, cout, stride, norm=True):
            layers = [nn.Conv2d(cin, cout, 4, stride, 1)]
            if norm:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(3, width, 2, norm=False),
            *block(width, width * 2, 2),
            *block(width * 2, width * 4, 2),
            *block(width * 4, width * 8, 1),
            nn.Conv2d(width * 8, 1, 4, 1, 1))

    def forward(self, x):
        return self.net(x * 2 - 1)
