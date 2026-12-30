import math
import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F


class _ConvBNAct(nn.Module):
    def __init__(
            self,
            in_ch,
            out_ch,
            kernel_size=1,
            padding=0,
            dilation=1,
            groups=1,
            act=True,
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class _DWConvBNAct(_ConvBNAct):
    def __init__(
            self,
            channels,
            kernel_size=3,
            padding=1,
            dilation=1,
            act=True,
    ):
        super().__init__(
            in_ch=channels,
            out_ch=channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            act=act,
        )


class ScaleAnchoredResidualizer(nn.Module):
    """
    Low-rank scale-anchored residualizer.

    Given:
        r0: rotation-sensitive candidate, [B, C, H, W]
        s0: scale-sensitive candidate,    [B, C, H, W]

    Estimate a sample-adaptive low-rank scale subspace Q_s from s0,
    then remove from r0 the component lying in this scale subspace:

        R_perp = R0 - alpha * Q_s Q_s^T R0

    This is asymmetric:
        - scale candidate is preserved as the anchor;
        - rotation candidate is residualized against the scale subspace;
        - scale itself is not suppressed or injected.
    """

    def __init__(
            self,
            channels,
            rank=4,
            alpha=1.0,
    ):
        super().__init__()

        channels = int(channels)
        rank = int(rank)

        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")

        rank = min(rank, channels)

        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                f"alpha should be in [0, 1], got {alpha}"
            )

        self.channels = channels
        self.rank = rank
        self.alpha = float(alpha)

        self.basis_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                channels,
                channels * rank,
                kernel_size=1,
                bias=True,
            ),
        )

    def forward(self, r0, s0):
        """
        Args:
            r0: [B, C, H, W]
            s0: [B, C, H, W]

        Returns:
            rotation:            [B, C, H, W]
            scale_aligned_leak:  [B, C, H, W]
            scale_basis:         [B, C, K]
        """

        if r0.shape != s0.shape:
            raise ValueError(
                f"r0 and s0 must have the same shape, "
                f"got {r0.shape} and {s0.shape}"
            )

        b, c, h, w = r0.shape

        if c != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, but got {c}"
            )

        # [B, C, K]
        basis = self.basis_head(s0).reshape(
            b,
            c,
            self.rank,
        )

        # Use FP32 for stable QR and projection under mixed precision.
        basis32 = basis.float()
        r32 = r0.float()

        # Orthonormal scale basis:
        # q: [B, C, K], q^T q = I
        q, _ = torch.linalg.qr(
            basis32,
            mode="reduced",
        )

        # coeff = Q_s^T R0
        # [B, K, H, W]
        coeff = torch.einsum(
            "bck,bchw->bkhw",
            q,
            r32,
        )

        # scale_aligned_leak = Q_s Q_s^T R0
        # [B, C, H, W]
        scale_aligned_leak = torch.einsum(
            "bck,bkhw->bchw",
            q,
            coeff,
        )

        # Remove the scale-correlated component from the rotation candidate.
        rotation = r32 - self.alpha * scale_aligned_leak

        return (
            rotation.to(dtype=r0.dtype),
            scale_aligned_leak.to(dtype=r0.dtype),
            q.to(dtype=r0.dtype),
        )


class SGD(nn.Module):
    """
    Sensing-Based Geometry Decoupling (SGD).

    Input:
        x: [B, C, H, W]

    Output:
        out: [B, C, H, W]

    Main logic:
        1) Directional probe produces a rotation-sensitive candidate R0.
        2) Receptive-field probe produces a scale-sensitive candidate S0.
        3) A low-rank scale subspace is estimated from S0.
        4) R0 is residualized against this scale subspace to obtain
           a scale-decoupled rotation residual R_perp.
        5) The rotation residual is projected back and subtracted from x.

    Important:
        The output is not x + scale_update.
        The scale factor remains in the feature map and is left for
        the following scale-processing module.
    """

    def __init__(
            self,
            in_channels,
            hidden_channels=None,
            reduction=4,
            min_hidden_channels=8,
            max_hidden_channels=64,
            direction_kernel=5,
            scale_dilations=(1, 2, 3),
            alpha=1.0,
            subspace_rank=4,
            init_gamma=0.8,
    ):
        super().__init__()

        assert len(scale_dilations) == 3
        assert 0.0 <= alpha <= 1.0

        self.in_channels = int(in_channels)

        if hidden_channels is None:
            hidden_channels = max(
                self.in_channels // reduction,
                min_hidden_channels,
            )
            hidden_channels = min(hidden_channels, max_hidden_channels)
            hidden_channels = min(hidden_channels, self.in_channels)

        self.hidden_channels = int(hidden_channels)

        subspace_rank = int(subspace_rank)
        subspace_rank = max(1, min(subspace_rank, self.hidden_channels))
        self.subspace_rank = subspace_rank

        k = int(direction_kernel)
        if k % 2 == 0:
            k += 1

        d1, d2, d3 = [int(d) for d in scale_dilations]

        # ------------------------------------------------
        # Shared compact feature
        # ------------------------------------------------
        self.reduce = _ConvBNAct(
            self.in_channels,
            self.hidden_channels,
            kernel_size=1,
            act=True,
        )

        # ------------------------------------------------
        # Rotation-sensitive directional probe
        # ------------------------------------------------
        self.rot_vertical = _DWConvBNAct(
            self.hidden_channels,
            kernel_size=(k, 1),
            padding=(k // 2, 0),
            act=True,
        )

        self.rot_horizontal = _DWConvBNAct(
            self.hidden_channels,
            kernel_size=(1, k),
            padding=(0, k // 2),
            act=True,
        )

        self.rot_local = _DWConvBNAct(
            self.hidden_channels,
            kernel_size=3,
            padding=1,
            act=True,
        )

        self.rot_fuse = _ConvBNAct(
            4 * self.hidden_channels,
            self.hidden_channels,
            kernel_size=1,
            act=True,
        )

        # ------------------------------------------------
        # Scale-sensitive receptive-field probe
        # This branch only provides a scale anchor.
        # It is not directly injected into the output.
        # ------------------------------------------------
        self.scale_d1 = _DWConvBNAct(
            self.hidden_channels,
            kernel_size=3,
            padding=d1,
            dilation=d1,
            act=True,
        )

        self.scale_d2 = _DWConvBNAct(
            self.hidden_channels,
            kernel_size=3,
            padding=d2,
            dilation=d2,
            act=True,
        )

        self.scale_d3 = _DWConvBNAct(
            self.hidden_channels,
            kernel_size=3,
            padding=d3,
            dilation=d3,
            act=True,
        )

        self.scale_fuse = _ConvBNAct(
            4 * self.hidden_channels,
            self.hidden_channels,
            kernel_size=1,
            act=True,
        )

        # ------------------------------------------------
        # Gates before residualization
        # ------------------------------------------------
        self.rot_gate = nn.Sequential(
            nn.Conv2d(
                self.hidden_channels,
                self.hidden_channels,
                kernel_size=1,
                bias=True,
            ),
            nn.Sigmoid(),
        )

        self.scale_gate = nn.Sequential(
            nn.Conv2d(
                self.hidden_channels,
                self.hidden_channels,
                kernel_size=1,
                bias=True,
            ),
            nn.Sigmoid(),
        )

        # ------------------------------------------------
        # Low-rank scale-anchored residualizer
        # ------------------------------------------------
        self.residualizer = ScaleAnchoredResidualizer(
            channels=self.hidden_channels,
            rank=self.subspace_rank,
            alpha=alpha,
        )

        # ------------------------------------------------
        # Rotation compensation projection
        # Only the processed rotation factor is mapped back.
        # No scale projection is injected into the output.
        # ------------------------------------------------
        self.rotation_proj = nn.Conv2d(
            self.hidden_channels,
            self.in_channels,
            kernel_size=1,
            bias=False,
        )

        # ------------------------------------------------
        # Bounded rotation suppression strength
        # ------------------------------------------------
        init_logit = self._safe_logit(init_gamma)

        self.gamma_rotation = nn.Parameter(
            torch.tensor(init_logit, dtype=torch.float32)
        )

    @staticmethod
    def _safe_logit(p):
        p = float(p)
        p = min(max(p, 1e-4), 1.0 - 1e-4)
        return math.log(p / (1.0 - p))

    def forward(self, x, return_factors=False):
        """
        Args:
            x: [B, C, H, W]
            return_factors: bool

        Returns:
            out: [B, C, H, W]

        If return_factors=True:
            out, factor_dict
        """

        # ------------------------------------------------
        # Shared compact feature
        # ------------------------------------------------
        u = self.reduce(x)

        # ------------------------------------------------
        # Rotation-sensitive candidate R0
        # ------------------------------------------------
        rv = self.rot_vertical(u)
        rh = self.rot_horizontal(u)
        rl = self.rot_local(u)

        r0 = self.rot_fuse(
            torch.cat(
                [
                    rv,
                    rh,
                    rv - rh,
                    rl,
                ],
                dim=1,
            )
        )

        # ------------------------------------------------
        # Scale-sensitive candidate S0
        # ------------------------------------------------
        s1 = self.scale_d1(u)
        s2 = self.scale_d2(u)
        s3 = self.scale_d3(u)

        s0 = self.scale_fuse(
            torch.cat(
                [
                    s2,
                    s1 - s2,
                    s2 - s3,
                    s1 - s3,
                ],
                dim=1,
            )
        )

        # ------------------------------------------------
        # Factor-specific gating before residualization
        # ------------------------------------------------
        rot_weight = self.rot_gate(r0)
        scale_weight = self.scale_gate(s0)

        r0_gated = rot_weight * r0
        s0_gated = scale_weight * s0

        # ------------------------------------------------
        # Low-rank scale-anchored residualization
        # rotation is the scale-decoupled rotation residual.
        # ------------------------------------------------
        rotation, rotation_scale_leak, scale_basis = self.residualizer(
            r0_gated,
            s0_gated,
        )

        # ------------------------------------------------
        # Rotation suppression in the original feature space
        # ------------------------------------------------
        rotation_cancel = self.rotation_proj(rotation)

        gamma_rotation = torch.sigmoid(self.gamma_rotation)

        # Key design:
        # Only suppress rotation-related residual.
        # Scale is not explicitly added; it remains in x/out.
        out = x - gamma_rotation * rotation_cancel

        if return_factors:
            return out, {
                # raw candidates
                "rotation_raw": r0,
                "scale_raw": s0,

                # gated candidates
                "rotation_gated": r0_gated,
                "scale_gated": s0_gated,

                # residualization results
                "rotation": rotation,
                "scale_anchor": s0_gated,
                "rotation_scale_leak": rotation_scale_leak,
                "scale_basis": scale_basis,

                # output-space rotation compensation
                "rotation_cancel": rotation_cancel,

                # gates
                "rotation_gate": rot_weight,
                "scale_gate": scale_weight,

                # strength
                "gamma_rotation": gamma_rotation,

            }

        return out


def channel_shuffle(x: Tensor, out: Tensor, groups: int) -> Tensor:
    batch_size, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups

    # reshape
    # [batch_size, num_channels, height, width] -> [batch_size, groups, channels_per_group, height, width]
    out = out.view(batch_size, groups, channels_per_group, height, width)

    out = torch.transpose(out, 1, 2).contiguous()

    # flatten
    out = out.view(batch_size, -1, height, width)

    return out


class MSDFC(nn.Module):
    def __init__(self, channels, reduction=16, k_size=3):
        super(MSDFC, self).__init__()
        self.channels = channels

        # 多尺度特征提取
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.aap = nn.AdaptiveAvgPool2d(2)

        # 动态卷积权重生成器
        self.dynamic_conv = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, k_size ** 2),
            nn.Softmax(dim=1)
        )

        # 门控融合模块
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )

        # 跨维度校准
        self.spatial_att = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()

        # branch1: Global Feature
        gap = self.gap(x)

        # ---------- branch2: Local Dynamic Conv ----------
        # 1) Generate weights [b, c, 9]
        conv_weights = self.dynamic_conv(gap.view(b, c))  # [b, 9]
        conv_weights = conv_weights.view(b, 1, 9).expand(-1, c, -1)  # [b, c, 9]

        # 2) unfold -> [b, c*9, h*w]
        x_unfold = F.unfold(x, kernel_size=3, padding=1)  # [b, c*9, h*w]
        x_unfold = x_unfold.view(b, c, 9, h * w)  # [b, c, 9, h*w]

        # 3) channel-wise conv : einsum  [b, c, h*w] -> [b, c, h, w]
        lap = torch.einsum('bck,bckn->bcn', conv_weights, x_unfold)
        lap = lap.view(b, c, h, w)
        # -------------------------------------------------------------

        # branch3: Regional Attention
        aap = self.aap(x)
        aap = F.interpolate(aap, size=(h, w), mode='bilinear')

        # Feature Fusion
        features = torch.cat([gap.expand_as(x), lap, aap], dim=1)
        channel_att = self.fusion(features)

        # Spatial Calibrate
        spatial_att = self.spatial_att(torch.mean(channel_att, dim=1, keepdim=True))

        # 3D Calibrate
        att_map = channel_att * spatial_att.expand_as(channel_att)

        return x * att_map + x




class GeometricProcessor(nn.Module):
    """Grouped SGD followed by GroupNorm, channel shuffle, and MS-DFC."""

    def __init__(self, channel, ratio=32):
        super(GeometricProcessor, self).__init__()
        self.groups = ratio
        self.gn = nn.GroupNorm(channel // self.groups, channel // self.groups)
        self.sgd = SGD(
            in_channels=channel // self.groups,
            init_gamma=0.8,
            alpha=1.0,
        )
        self.msdfc = MSDFC(channel)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)
        group_x_dec = self.sgd(group_x)
        out = self.gn(group_x_dec)
        out = channel_shuffle(x, out, self.groups)
        out = self.msdfc(out)
        return out


def get_geometric_processor(attention='GeometricProcessor', channel=384):
    if attention.lower() == 'geometricprocessor':
        return GeometricProcessor(channel=channel)
    elif attention is None:
        print('There is no attention in the model')
        return nn.Identity()
