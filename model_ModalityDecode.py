import torch
import torch.nn as nn
import torch.nn.functional as F
from functions import SpatialTransformer
from torch.distributions.normal import Normal
from functions import SpatialTransformer2
from module import FeatureCorrection_s2c, SpatialAttention


class FuseBlock(nn.Module):
    def __init__(self, in_channels):
        super(FuseBlock, self).__init__()
        self.conv = nn.Conv3d(2 * in_channels, in_channels, 3, 1, 1)
        self.norm = nn.InstanceNorm3d(in_channels)
        self.relu = nn.ReLU()

    def forward(self, x, y):
        fea = torch.cat((x, y), dim=1)
        fea = self.conv(fea)
        fea = self.relu(self.norm(fea))
        return fea


class DualPath_encoder(nn.Module):
    def __init__(self):
        super(DualPath_encoder, self).__init__()

        self.Co_layer_1 = nn.Conv3d(1, 16, 3, stride=1, padding=1)
        self.Co_layer_2 = nn.Conv3d(16, 32, 3, stride=2, padding=1)
        self.Co_layer_3 = nn.Conv3d(32, 32, 3, stride=2, padding=1)
        self.Co_layer_4 = nn.Conv3d(32, 64, 3, stride=2, padding=1)
        self.Co_layer_5 = nn.Conv3d(64, 64, 3, stride=2, padding=1)

        self.conv_2_f = nn.Conv3d(16, 32, 3, stride=2, padding=1)
        self.conv_3_f = nn.Conv3d(32, 32, 3, stride=2, padding=1)
        self.conv_4_f = nn.Conv3d(32, 64, 3, stride=2, padding=1)
        self.conv_5_f = nn.Conv3d(64, 64, 3, stride=2, padding=1)
        self.conv_2_m = nn.Conv3d(16, 32, 3, stride=2, padding=1)
        self.conv_3_m = nn.Conv3d(32, 32, 3, stride=2, padding=1)
        self.conv_4_m = nn.Conv3d(32, 64, 3, stride=2, padding=1)
        self.conv_5_m = nn.Conv3d(64, 64, 3, stride=2, padding=1)


        self.relu = nn.LeakyReLU(0.2)
        self.bn_16 = nn.InstanceNorm3d(16)
        self.bn_32 = nn.InstanceNorm3d(32)
        self.bn_64 = nn.InstanceNorm3d(64)

        self.SCP_layer1_f = FeatureCorrection_s2c(dim=16)
        self.SCP_layer2_f = FeatureCorrection_s2c(dim=32)
        self.SCP_layer3_f = FeatureCorrection_s2c(dim=32)
        self.SCP_layer4_f = FeatureCorrection_s2c(dim=64)
        self.SCP_layer5_f = FeatureCorrection_s2c(dim=64)

        self.SCP_layer1_m = FeatureCorrection_s2c(dim=16)
        self.SCP_layer2_m = FeatureCorrection_s2c(dim=32)
        self.SCP_layer3_m = FeatureCorrection_s2c(dim=32)
        self.SCP_layer4_m = FeatureCorrection_s2c(dim=64)
        self.SCP_layer5_m = FeatureCorrection_s2c(dim=64)

        self.TriD_layer1 = Domain_adaptiveDcouplingDriven(in_channels=16, pool_size=32)
        self.TriD_layer2 = Domain_adaptiveDcouplingDriven(in_channels=32, pool_size=16)
        self.TriD_layer3 = Domain_adaptiveDcouplingDriven(in_channels=32, pool_size=8)
        self.TriD_layer4 = Domain_adaptiveDcouplingDriven(in_channels=64, pool_size=4)
        self.TriD_layer5 = Domain_adaptiveDcouplingDriven(in_channels=64, pool_size=2)

    def forward(self, fixed, moving):
        fix_x1 = self.Co_layer_1(fixed)
        fix_x1 = self.bn_16(fix_x1)
        fix_x1 = self.relu(fix_x1)
        fix_s1, fix_m1 = self.SCP_layer1_f(fix_x1)
        f_pre_s1, f_pre_m1 = self.TriD_layer1(fix_s1, fix_m1)

        fix_s1_down = self.conv_2_f(fix_s1)
        fix_s1_down = self.bn_32(fix_s1_down)
        fix_x2 = self.Co_layer_2(fix_x1)
        fix_x2 = self.bn_32(fix_x2)
        fix_x2 = self.relu(fix_x2)
        fix_s2, fix_m2 = self.SCP_layer2_f(fix_x2 + fix_s1_down)
        f_pre_s2, f_pre_m2 = self.TriD_layer2(fix_s2, fix_m2)

        fix_s2_down = self.conv_3_f(fix_s2)
        fix_s2_down = self.bn_32(fix_s2_down)
        fix_x3 = self.Co_layer_3(fix_x2)
        fix_x3 = self.bn_32(fix_x3)
        fix_x3 = self.relu(fix_x3)
        fix_s3, fix_m3 = self.SCP_layer3_f(fix_x3 + fix_s2_down)
        f_pre_s3, f_pre_m3 = self.TriD_layer3(fix_s3, fix_m3)

        fix_s3_down = self.conv_4_f(fix_s3)
        fix_s3_down = self.bn_64(fix_s3_down)
        fix_x4 = self.Co_layer_4(fix_x3)
        fix_x4 = self.bn_64(fix_x4)
        fix_x4 = self.relu(fix_x4)
        fix_s4, fix_m4 = self.SCP_layer4_f(fix_x4 + fix_s3_down)
        f_pre_s4, f_pre_m4 = self.TriD_layer4(fix_s4, fix_m4)

        fix_s4_down = self.conv_5_f(fix_s4)
        fix_s4_down = self.bn_64(fix_s4_down)
        fix_x5 = self.Co_layer_5(fix_x4)
        fix_x5 = self.bn_64(fix_x5)
        fix_x5 = self.relu(fix_x5)
        fix_s5, fix_m5 = self.SCP_layer5_f(fix_x5 + fix_s4_down)
        f_pre_s5, f_pre_m5 = self.TriD_layer5(fix_s5, fix_m5)

        mov_x1 = self.Co_layer_1(moving)
        mov_x1 = self.bn_16(mov_x1)
        mov_x1 = self.relu(mov_x1)
        mov_s1, mov_m1 = self.SCP_layer1_m(mov_x1)
        m_pre_s1, m_pre_m1 = self.TriD_layer1(mov_s1, mov_m1)

        mov_s1_down = self.conv_2_m(mov_s1)
        mov_s1_down = self.bn_32(mov_s1_down)
        mov_x2 = self.Co_layer_2(mov_x1)
        mov_x2 = self.bn_32(mov_x2)
        mov_x2 = self.relu(mov_x2)
        mov_s2, mov_m2 = self.SCP_layer2_m(mov_x2 + mov_s1_down)
        m_pre_s2, m_pre_m2 = self.TriD_layer2(mov_s2, mov_m2)

        mov_s2_down = self.conv_3_m(mov_s2)
        mov_s2_down = self.bn_32(mov_s2_down)
        mov_x3 = self.Co_layer_3(mov_x2)
        mov_x3 = self.bn_32(mov_x3)
        mov_x3 = self.relu(mov_x3)
        mov_s3, mov_m3 = self.SCP_layer3_m(mov_x3 + mov_s2_down)
        m_pre_s3, m_pre_m3 = self.TriD_layer3(mov_s3, mov_m3)

        mov_s3_down = self.conv_4_m(mov_s3)
        mov_s3_down = self.bn_64(mov_s3_down)
        mov_x4 = self.Co_layer_4(mov_x3)
        mov_x4 = self.bn_64(mov_x4)
        mov_x4 = self.relu(mov_x4)
        mov_s4, mov_m4 = self.SCP_layer4_m(mov_x4 + mov_s3_down)
        m_pre_s4, m_pre_m4 = self.TriD_layer4(mov_s4, mov_m4)

        mov_s4_down = self.conv_5_m(mov_s4)
        mov_s4_down = self.bn_64(mov_s4_down)
        mov_x5 = self.Co_layer_5(mov_x4)
        mov_x5 = self.bn_64(mov_x5)
        mov_x5 = self.relu(mov_x5)
        mov_s5, mov_m5 = self.SCP_layer5_m(mov_x5 + mov_s4_down)
        m_pre_s5, m_pre_m5 = self.TriD_layer5(mov_s5, mov_m5)

        return fix_s1, mov_s1, fix_s2, mov_s2, fix_s3, mov_s3, fix_s4, mov_s4, fix_s5, mov_s5, \
            fix_m1, mov_m1, fix_m2, mov_m2, fix_m3, mov_m3, fix_m4, mov_m4, fix_m5, mov_m5, \
            f_pre_s1, f_pre_m1, f_pre_s2, f_pre_m2, f_pre_s3, f_pre_m3, f_pre_s4, f_pre_m4, f_pre_s5, f_pre_m5, \
            m_pre_s1, m_pre_m1, m_pre_s2, m_pre_m2, m_pre_s3, m_pre_m3, m_pre_s4, m_pre_m4, m_pre_s5, m_pre_m5


class Domain_adaptiveDcouplingDriven(nn.Module):
    def __init__(self, in_channels, pool_size):
        super(Domain_adaptiveDcouplingDriven, self).__init__()
        self.classifier_structure = Feature_classifier(in_channels, pool_size)
        self.classifier_modality = Feature_classifier(in_channels, pool_size)

    def forward(self, x1, x2):
        pre_structure = self.classifier_structure(x1)
        pre_modality = self.classifier_modality(x2)
        return pre_structure, pre_modality


class Feature_classifier(nn.Module):
    def __init__(self, in_channels, pool_size):
        super(Feature_classifier, self).__init__()
        self.pool = nn.AvgPool3d(kernel_size=pool_size, stride=pool_size)
        self.fc1 = nn.Linear(in_channels * 5 * 6 * 4, 256)

        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 64)

        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, 2)
        self.softmax = nn.Softmax(dim=0)

    def forward(self, x):
        x = self.pool(x)
        x = torch.flatten(x, 0)

        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.softmax(x)
        return x


class CrossEntropySoftTarget(nn.Module):
    def __init__(self, size_average=True):
        super(CrossEntropySoftTarget, self).__init__()
        self.size_average = size_average

    def forward(self, pred, target):

        prob = pred.clamp(min=1e-6, max=1.0)
        log_prob = torch.log(prob)

        batch_loss = - (target * log_prob).sum(dim=-1)

        if self.size_average:
            return batch_loss.mean()
        else:
            return batch_loss.sum()


class RegHead_block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scale: int, plus: bool):
        super().__init__()
        if plus:
            self.conv1 = nn.Sequential(
                nn.Conv3d(in_channels * scale + 3, in_channels, kernel_size=3, padding=1, stride=1),
                nn.InstanceNorm3d(in_channels),
                nn.LeakyReLU(0.2),
            )
        else:
            self.conv1 = nn.Sequential(
                nn.Conv3d(in_channels * scale, in_channels, kernel_size=3, padding=1, stride=1),
                nn.InstanceNorm3d(in_channels),
                nn.LeakyReLU(0.2),
            )

        self.reg_head = nn.Conv3d(in_channels, 3, kernel_size=3, stride=1, padding='same')
        self.reg_head.weight = nn.Parameter(Normal(0, 1e-5).sample(self.reg_head.weight.shape))
        self.reg_head.bias = nn.Parameter(torch.zeros(self.reg_head.bias.shape))

    def forward(self, x_in):
        x_in = self.conv1(x_in)
        flow = self.reg_head(x_in)
        return flow


class ResizeTransformer_block(nn.Module):
    def __init__(self, resize_factor, mode='trilinear', isimg=False):
        super().__init__()
        self.factor = resize_factor
        self.mode = mode
        self.isimg = isimg

    def forward(self, x):
        if self.isimg:
            x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
        else:
            if self.factor < 1:
                x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
                x = self.factor * x

            elif self.factor > 1:
                x = self.factor * x
                x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
        return x


class DualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm1 = nn.InstanceNorm3d(out_channels)
        self.act1 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x_out = self.act1(x)
        return x_out


class DeconvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=2, stride=2):
        super().__init__()
        self.deconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride)
        self.norm = nn.InstanceNorm3d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.deconv(x)
        x = self.norm(x)
        x_out = self.act(x)
        return x_out


class Flow_decoder(nn.Module):
    def __init__(self):
        super(Flow_decoder, self).__init__()

        self.conv_5 = DualConvBlock(64 * 2, 64)
        self.conv_4 = DualConvBlock(64 * 2, 64)
        self.conv_3 = DualConvBlock(32 * 2, 32)
        self.conv_2 = DualConvBlock(32 * 2, 32)
        self.conv_1 = DualConvBlock(16 * 2, 16)

        self.conv_fine_4 = DualConvBlock(64 * 2 + 3, 64)
        self.conv_fine_3 = DualConvBlock(32 * 2 + 3, 32)
        self.conv_fine_2 = DualConvBlock(32 * 2 + 3, 32)
        self.conv_fine_1 = DualConvBlock(16 * 2 + 3, 16)

        self.upsample_4 = DeconvBlock(64, 64)
        self.upsample_3 = DeconvBlock(64, 32)
        self.upsample_2 = DeconvBlock(32, 32)
        self.upsample_1 = DeconvBlock(32, 16)

        self.reg_head_5 = RegHead_block(64, 64, scale=1, plus=False)
        self.reg_head_4 = RegHead_block(64, 64, scale=1, plus=False)
        self.reg_head_3 = RegHead_block(32, 32, scale=1, plus=False)
        self.reg_head_2 = RegHead_block(32, 32, scale=1, plus=False)
        self.reg_head_1 = RegHead_block(16, 16, scale=1, plus=False)

        self.fine_reghead_4 = RegHead_block(64, 64, scale=1, plus=False)
        self.fine_reghead_3 = RegHead_block(32, 32, scale=1, plus=False)
        self.fine_reghead_2 = RegHead_block(32, 32, scale=1, plus=False)
        self.fine_reghead_1 = RegHead_block(16, 16, scale=1, plus=False)

        self.fc = nn.Conv3d(16, 3, 3, stride=1, padding=1, bias=False)
        self.resize_flow = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.spatialTransformer = SpatialTransformer2()

    def forward(self, encoder_result):
        fix_s1, mov_s1, fix_s2, mov_s2, fix_s3, mov_s3, fix_s4, mov_s4, fix_s5, mov_s5 = encoder_result

        cat = torch.cat([fix_s5, mov_s5], dim=1)
        conv_corr_5 = self.conv_5(cat)
        flow_5 = self.reg_head_5(conv_corr_5)

        flow_5_up = self.resize_flow(flow_5)
        mov_s4 = self.spatialTransformer(mov_s4, flow_5_up)

        conv_corr_5_up = self.upsample_4(conv_corr_5)
        cat = torch.cat([mov_s4, fix_s4], dim=1)
        conv_corr_4 = self.conv_4(cat)
        flow_4 = self.reg_head_4(conv_corr_4)
        flow_4 = flow_4 + flow_5_up
        cat = torch.cat([flow_4, conv_corr_4, conv_corr_5_up], dim=1)
        conv_fine_4 = self.conv_fine_4(cat)
        fine_flow_4 = self.fine_reghead_4(conv_fine_4)
        flow_4 = flow_4 + fine_flow_4

        flow_4_up = self.resize_flow(flow_4)
        mov_s3 = self.spatialTransformer(mov_s3, flow_4_up)

        conv_fine_4_up = self.upsample_3(conv_fine_4)
        cat = torch.cat([mov_s3, fix_s3], dim=1)
        conv_corr_3 = self.conv_3(cat)
        flow_3 = self.reg_head_3(conv_corr_3)
        flow_3 = flow_3 + flow_4_up
        cat = torch.cat([flow_3, conv_corr_3, conv_fine_4_up], dim=1)
        conv_fine_3 = self.conv_fine_3(cat)
        fine_flow_3 = self.fine_reghead_3(conv_fine_3)
        flow_3 = flow_3 + fine_flow_3

        flow_3_up = self.resize_flow(flow_3)
        mov_s2 = self.spatialTransformer(mov_s2, flow_3_up)

        conv_fine_3_up = self.upsample_2(conv_fine_3)
        cat = torch.cat([mov_s2, fix_s2], dim=1)
        conv_corr_2 = self.conv_2(cat)
        flow_2 = self.reg_head_2(conv_corr_2)
        flow_2 = flow_2 + flow_3_up
        cat = torch.cat([flow_2, conv_corr_2, conv_fine_3_up], dim=1)
        conv_fine_2 = self.conv_fine_2(cat)
        fine_flow_2 = self.fine_reghead_2(conv_fine_2)
        flow_2 = flow_2 + fine_flow_2

        flow_2_up = self.resize_flow(flow_2)
        mov_s1 = self.spatialTransformer(mov_s1, flow_2_up)

        conv_fine_2_up = self.upsample_1(conv_fine_2)
        cat = torch.cat([mov_s1, fix_s1], dim=1)
        conv_corr_1 = self.conv_1(cat)
        flow_1 = self.reg_head_1(conv_corr_1)
        flow_1 = flow_1 + flow_2_up
        cat = torch.cat([flow_1, conv_corr_1, conv_fine_2_up], dim=1)
        conv_fine_1 = self.conv_fine_1(cat)
        fine_flow_1 = self.fine_reghead_1(conv_fine_1)
        flow_1 = flow_1 + fine_flow_1
        return flow_1


class SelfChannelPartitioning(nn.Module):
    def __init__(self, in_channels):
        super(SelfChannelPartitioning, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)

        self.fc1_s = nn.Conv3d(in_channels, in_channels * 2, 1, bias=False)
        self.fc2_s = nn.Conv3d(in_channels * 2, in_channels, 1, bias=False)

        self.fc1_m = nn.Conv3d(in_channels, in_channels * 2, 1, bias=False)
        self.fc2_m = nn.Conv3d(in_channels * 2, in_channels, 1, bias=False)

        self.temp1 = nn.Parameter(torch.ones([2, in_channels, 1, 1, 1], dtype=torch.float32), requires_grad=True)
        self.temp2 = nn.Parameter(torch.ones([2, in_channels, 1, 1, 1], dtype=torch.float32), requires_grad=True)

        self.relu = nn.LeakyReLU(0.2)
        self.sigmoid = nn.Sigmoid()
        self.bn = nn.BatchNorm3d(in_channels)

    def forward(self, x):
        x_avg_s = self.avg_pool(x)
        x_avg_m = self.avg_pool(x)
        x_max_s = self.max_pool(x)
        x_max_m = self.max_pool(x)

        avg_out_s = self.fc2_s(self.relu(self.fc1_s(x_avg_s * self.temp1[0] + x_max_s * self.temp1[1])))
        avg_out_m = self.fc2_m(self.relu(self.fc1_m(x_avg_m * self.temp2[0] + x_max_m * self.temp2[1])))
        attn_s = self.sigmoid(avg_out_s)
        attn_m = self.sigmoid(avg_out_m)

        x_s = x * attn_s
        x_s = self.bn(x_s)
        x_s = self.relu(x_s)
        x_m = x * attn_m
        x_m = self.bn(x_m)
        x_m = self.relu(x_m)

        return x_s, x_m


class Decouple(nn.Module):
    def __init__(self, dim, kernel_size):
        super(Decouple, self).__init__()

        self.dim = dim
        self.kernel_size = kernel_size
        self.cs = SelfChannelPartitioning(self.dim)
        self.sa = SpatialAttention(self.kernel_size)

    def forward(self, x):
        x_s1, x_m1 = self.cs(x)
        x_s2, x_m2 = self.sa(x)
        return x_s1 + x_s2, x_m1 + x_m2


class DRPDnet(nn.Module):
    def __init__(self, vol_size):
        super(DRPDnet, self).__init__()
        self.vol_size = vol_size
        self.encoder = DualPath_encoder()
        self.decoder_s = Flow_decoder()
        self.decoder_m = Flow_decoder()
        self.spatialTransformer = SpatialTransformer(self.vol_size)

    def forward(self, fixed, moving, mode, epoch, alpha):

        if mode == 'train':
            (fix_s1, mov_s1, fix_s2, mov_s2, fix_s3, mov_s3, fix_s4, mov_s4, fix_s5, mov_s5,
             fix_m1, mov_m1, fix_m2, mov_m2, fix_m3, mov_m3, fix_m4, mov_m4, fix_m5, mov_m5,
             f_pre_s1, f_pre_m1, f_pre_s2, f_pre_m2, f_pre_s3, f_pre_m3, f_pre_s4, f_pre_m4, f_pre_s5, f_pre_m5,
             m_pre_s1, m_pre_m1, m_pre_s2, m_pre_m2, m_pre_s3, m_pre_m3, m_pre_s4, m_pre_m4, m_pre_s5, m_pre_m5) = self.encoder(fixed, moving)

            features_s = fix_s1, mov_s1, fix_s2, mov_s2, fix_s3, mov_s3, fix_s4, mov_s4, fix_s5, mov_s5
            features_m = fix_m1, mov_m1, fix_m2, mov_m2, fix_m3, mov_m3, fix_m4, mov_m4, fix_m5, mov_m5

            flow_s = self.decoder_s(features_s)
            flow_m = self.decoder_m(features_m)
            warped_us_s = self.spatialTransformer(moving, flow_s)
            warped_us_m = self.spatialTransformer(moving, flow_m)

            return flow_s, flow_m, warped_us_s, warped_us_m, \
                f_pre_s1, f_pre_m1, f_pre_s2, f_pre_m2, f_pre_s3, f_pre_m3, f_pre_s4, f_pre_m4, f_pre_s5, f_pre_m5, \
                m_pre_s1, m_pre_m1, m_pre_s2, m_pre_m2, m_pre_s3, m_pre_m3, m_pre_s4, m_pre_m4, m_pre_s5, m_pre_m5

        if mode == 'test':
            (fix_s1, mov_s1, fix_s2, mov_s2, fix_s3, mov_s3, fix_s4, mov_s4, fix_s5, mov_s5,
             fix_m1, mov_m1, fix_m2, mov_m2, fix_m3, mov_m3, fix_m4, mov_m4, fix_m5, mov_m5,
             f_pre_s1, f_pre_m1, f_pre_s2, f_pre_m2, f_pre_s3, f_pre_m3, f_pre_s4, f_pre_m4, f_pre_s5, f_pre_m5,
             m_pre_s1, m_pre_m1, m_pre_s2, m_pre_m2, m_pre_s3, m_pre_m3, m_pre_s4, m_pre_m4, m_pre_s5, m_pre_m5) = self.encoder(fixed, moving)

            features_s = fix_s1, mov_s1, fix_s2, mov_s2, fix_s3, mov_s3, fix_s4, mov_s4, fix_s5, mov_s5
            features_m = fix_m1, mov_m1, fix_m2, mov_m2, fix_m3, mov_m3, fix_m4, mov_m4, fix_m5, mov_m5

            flow_s = self.decoder_s(features_s)
            flow_m = self.decoder_m(features_m)
            warped_us_s = self.spatialTransformer(moving, flow_s)
            warped_us_m = self.spatialTransformer(moving, flow_m)

            return flow_s, flow_m, warped_us_s, warped_us_m, fix_s1, mov_s1, fix_m1, mov_m1
