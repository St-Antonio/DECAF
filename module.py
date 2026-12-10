import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
import math


class ChannelWeights(nn.Module):
    def __init__(self, dim, reduction=2):
        super(ChannelWeights, self).__init__()
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.mlp_s = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim * 2 // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(self.dim * 2 // reduction, self.dim),
            nn.Sigmoid())
        self.mlp_m = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim * 2 // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(self.dim * 2 // reduction, self.dim),
            nn.Sigmoid())

    def forward(self, x):
        B, _, D, H, W = x.shape
        avg = self.avg_pool(x).view(B, self.dim)
        max = self.max_pool(x).view(B, self.dim)

        y = torch.cat((avg, max), dim=1)
        y_s = self.mlp_s(y).view(B, self.dim, 1, 1, 1)
        y_m = self.mlp_m(y).view(B, self.dim, 1, 1, 1)

        return y_s, y_m


class SpatialWeights(nn.Module):
    def __init__(self, dim, reduction=1):
        super(SpatialWeights, self).__init__()
        self.dim = dim
        self.mlp_s = nn.Sequential(
            nn.Conv3d(self.dim, self.dim // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(self.dim // reduction, self.dim, kernel_size=1),
            nn.Sigmoid())
        self.mlp_m = nn.Sequential(
            nn.Conv3d(self.dim, self.dim // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(self.dim // reduction, self.dim, kernel_size=1),
            nn.Sigmoid())

    def forward(self, x):
        B, _, D, H, W = x.shape
        x_s = self.mlp_s(x)
        x_m = self.mlp_m(x)
        return x_s, x_m


class FeatureCorrection_s2c(nn.Module):
    def __init__(self, dim, reduction=1, eps=1e-8):
        super(FeatureCorrection_s2c, self).__init__()
        self.eps = eps
        self.spatial_weights = SpatialWeights(dim=dim, reduction=reduction)
        self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)
        self.bn = nn.InstanceNorm3d(dim)
        self.relu = nn.LeakyReLU(0.2)

    @classmethod
    def _init_weights(cls, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x_cha_s, x_cha_m = self.channel_weights(x)
        x_spa_s, x_spa_m = self.spatial_weights(x)

        xs = (x_spa_s + x_cha_s) * x
        xm = (x_spa_m + x_cha_m) * x
        xs = self.bn(xs)
        xs = self.relu(xs)
        xm = self.bn(xm)
        xm = self.relu(xm)

        return xs, xm


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.convs = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
        self.convm = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        init_x = x
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x_s = self.sigmoid(self.convs(x)) * init_x
        x_m = self.sigmoid(self.convm(x)) * init_x
        return x_s, x_m

