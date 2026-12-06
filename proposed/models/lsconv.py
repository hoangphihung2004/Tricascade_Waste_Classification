from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_KERNEL_TYPES = ("square", "strip", "dilated3x3")
VALID_RFS = (5, 7, 9, 11)
VALID_PLACEMENTS = ("local_residual", "local_replace", "post_block")

# Exact dilation schedules for stacked 3x3 depthwise convolutions:
#   RF_new = RF_prev + (3 - 1) * d
# Always starts with d=1 to eliminate gridding artifacts, and keeps max d=2 (safe on 6x6 Stage 4).
DILATED_3X3_SCHEDULES: Dict[int, Sequence[int]] = {
    5: (1, 1),      # 3 -> 5
    7: (1, 2),      # 3 -> 7
    9: (1, 1, 2),   # 3 -> 5 -> 9
    11: (1, 2, 2),  # 3 -> 7 -> 11
}


def _build_lkp_spatial(
    channels: int,
    kernel_type: str,
    rf: int,
) -> nn.Sequential:
    """
    Build the spatial perception core inside LKP (See Large) for controlled 3-way ablation
    at an identical effective receptive field (rf in {5, 7, 9, 11}):
      - 'square':     Original LSNet (CVPR 2025) DWConv KxK -> BN -> SiLU
      - 'strip':      Factorized DWConv 1xK -> DWConv Kx1 -> BN -> SiLU
      - 'dilated3x3': Stacked DWConv 3x3 with anti-gridding dilations (starting at d=1)
    """
    if kernel_type not in VALID_KERNEL_TYPES:
        raise ValueError(f"Unsupported kernel_type='{kernel_type}'. Expected one of {VALID_KERNEL_TYPES}.")
    if rf not in VALID_RFS:
        raise ValueError(f"Unsupported rf={rf}. Expected one of {VALID_RFS}.")

    layers: List[nn.Module] = []
    if kernel_type == "square":
        pad = rf // 2
        layers.extend(
            [
                nn.Conv2d(channels, channels, kernel_size=rf, stride=1, padding=pad, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            ]
        )
    elif kernel_type == "strip":
        pad = rf // 2
        layers.extend(
            [
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=(1, rf),
                    stride=1,
                    padding=(0, pad),
                    groups=channels,
                    bias=False,
                ),
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=(rf, 1),
                    stride=1,
                    padding=(pad, 0),
                    groups=channels,
                    bias=False,
                ),
                nn.BatchNorm2d(channels),
                nn.SiLU(inplace=True),
            ]
        )
    elif kernel_type == "dilated3x3":
        for d in DILATED_3X3_SCHEDULES[rf]:
            layers.extend(
                [
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=3,
                        stride=1,
                        padding=d,
                        dilation=d,
                        groups=channels,
                        bias=False,
                    ),
                    nn.BatchNorm2d(channels),
                    nn.SiLU(inplace=True),
                ]
            )

    seq = nn.Sequential(*layers)
    for m in seq.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    return seq


class LSConv(nn.Module):
    """
    Clean LSNet-style 'See Large, Focus Small' Convolution (100% MobileViT-native BN + SiLU, no alpha):
      1. LKP (See Large):
           Conv 1x1 (C -> C/2) -> BN -> SiLU -> LKP_Spatial(RF) -> Conv 1x1 (C/2 -> G * 9) -> Softmax(3x3)
      2. SKA (Focus Small, when use_ska=True):
           Dynamic grouped 3x3 aggregation on X using weights W from LKP -> Conv 1x1 (C -> C) -> BN
      3. Ablation LKP-Only (when use_ska=False):
           Conv 1x1 (C -> C/2) -> BN -> SiLU -> LKP_Spatial(RF) -> Conv 1x1 (C/2 -> C) -> BN

    Modes:
      - residual=True  (Local-Residual / Post-Block): Y = X + BN(Conv1x1(Z)), BN.weight init = 0.05
      - residual=False (Local-Replace for conv_kxk):  Y = SiLU(BN(Conv1x1(Z))), BN.weight init = 1.0
    """

    def __init__(
        self,
        channels: int,
        kernel_type: str = "square",
        rf: int = 7,
        group_chs: int = 8,
        use_ska: bool = True,
        residual: bool = True,
        residual_init_gamma: float = 0.05,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_type = str(kernel_type)
        self.rf = int(rf)
        self.use_ska = bool(use_ska)
        self.residual = bool(residual)

        mid = max(16, self.channels // 2)
        self.lkp_in = nn.Sequential(
            nn.Conv2d(self.channels, mid, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        nn.init.kaiming_normal_(self.lkp_in[0].weight, mode="fan_out", nonlinearity="relu")

        self.lkp_spatial = _build_lkp_spatial(mid, kernel_type=self.kernel_type, rf=self.rf)

        if self.use_ska:
            groups = max(1, self.channels // int(group_chs))
            while self.channels % groups != 0 and groups > 1:
                groups -= 1
            self.groups = groups
            self.c_per_g = self.channels // self.groups

            self.lkp_head = nn.Conv2d(mid, self.groups * 9, kernel_size=1, stride=1, padding=0, bias=True)
            nn.init.kaiming_normal_(self.lkp_head.weight, mode="fan_out", nonlinearity="relu")
            with torch.no_grad():
                self.lkp_head.bias.zero_()
                if not self.residual:
                    # Bias center position (index 4 of 3x3) in replace mode for stable identity-like start
                    self.lkp_head.bias.view(self.groups, 9)[:, 4].fill_(2.0)

            self.out_conv = nn.Conv2d(self.channels, self.channels, kernel_size=1, stride=1, padding=0, bias=False)
        else:
            self.groups = 0
            self.c_per_g = 0
            self.lkp_head = None
            self.out_conv = nn.Conv2d(mid, self.channels, kernel_size=1, stride=1, padding=0, bias=False)

        nn.init.kaiming_normal_(self.out_conv.weight, mode="fan_out", nonlinearity="relu")
        self.out_bn = nn.BatchNorm2d(self.channels)
        with torch.no_grad():
            if self.residual:
                self.out_bn.weight.fill_(float(residual_init_gamma))
            else:
                self.out_bn.weight.fill_(1.0)
            self.out_bn.bias.zero_()

        self.out_act = nn.Identity() if self.residual else nn.SiLU(inplace=True)

    @torch.no_grad()
    def get_stats(self) -> Dict[str, float]:
        return {
            "out_bn_gamma_abs_mean": round(float(self.out_bn.weight.abs().mean().item()), 4),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        u = self.lkp_spatial(self.lkp_in(x))

        if self.use_ska and self.lkp_head is not None:
            attn = self.lkp_head(u).view(b, self.groups, 9, h * w)
            attn = torch.softmax(attn, dim=2)
            x_unf = F.unfold(x, kernel_size=3, padding=1).view(b, self.groups, self.c_per_g, 9, h * w)
            z = (x_unf * attn.unsqueeze(2)).sum(dim=3).reshape(b, c, h, w)
        else:
            z = u

        out = self.out_bn(self.out_conv(z))
        if self.residual:
            return x + out
        return self.out_act(out)


def attach_lsconv_to_mobilevit(
    model: nn.Module,
    placement: str = "local_residual",
    kernel_type: str = "square",
    rf: int = 7,
    use_ska: bool = True,
    stages: Sequence[int] = (2, 3, 4),
    residual_init_gamma: float = 0.05,
) -> Dict[str, LSConv]:
    """
    Install LSConv into timm MobileViT-XXS stages[2, 3, 4] cleanly without altering
    MobileViTBlock's pretrained Transformer or Fusion layers.

    Placements:
      - 'local_residual': orig_block.conv_kxk -> Sequential(orig_block.conv_kxk, LSConv(residual=True))
      - 'local_replace':  orig_block.conv_kxk -> LSConv(residual=False)
      - 'post_block':     model.stages[s]     -> Sequential(model.stages[s], LSConv(residual=True))
    """
    if placement not in VALID_PLACEMENTS:
        raise ValueError(f"Unsupported placement='{placement}'. Expected one of {VALID_PLACEMENTS}.")

    installed: Dict[str, LSConv] = {}
    for st_idx in stages:
        mvit_block = model.stages[st_idx][1]
        in_chs = int(mvit_block.conv_kxk.conv.out_channels)
        lsconv = LSConv(
            channels=in_chs,
            kernel_type=kernel_type,
            rf=rf,
            group_chs=8,
            use_ska=use_ska,
            residual=(placement != "local_replace"),
            residual_init_gamma=residual_init_gamma,
        )

        if placement == "local_residual":
            mvit_block.conv_kxk = nn.Sequential(mvit_block.conv_kxk, lsconv)
        elif placement == "local_replace":
            mvit_block.conv_kxk = lsconv
        elif placement == "post_block":
            model.stages[st_idx] = nn.Sequential(model.stages[st_idx], lsconv)

        installed[f"s{st_idx}"] = lsconv

    return installed
