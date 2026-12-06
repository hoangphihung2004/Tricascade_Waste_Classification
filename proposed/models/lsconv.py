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


def _conv2d_bn(
    in_ch: int,
    out_ch: int,
    kernel_size=1,
    stride: int = 1,
    padding=0,
    dilation: int = 1,
    groups: int = 1,
) -> nn.Sequential:
    conv = nn.Conv2d(
        in_ch,
        out_ch,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=False,
    )
    nn.init.xavier_uniform_(conv.weight)
    return nn.Sequential(conv, nn.BatchNorm2d(out_ch))


def _build_lkp_spatial(
    channels: int,
    kernel_type: str,
    rf: int,
) -> nn.Sequential:
    """
    Build the spatial perception layer `cv2` inside LKP (See Large) for controlled 3-way ablation
    at an identical effective receptive field (rf in {5, 7, 9, 11}):
      - 'square':     Exact official LSNet (THU-MIG, CVPR 2025): DWConv KxK -> BN
      - 'strip':      Factorized DWConv 1xK -> DWConv Kx1 -> BN
      - 'dilated3x3': Stacked DWConv 3x3 with anti-gridding dilations (starting at d=1)
    """
    if kernel_type not in VALID_KERNEL_TYPES:
        raise ValueError(f"Unsupported kernel_type='{kernel_type}'. Expected one of {VALID_KERNEL_TYPES}.")
    if rf not in VALID_RFS:
        raise ValueError(f"Unsupported rf={rf}. Expected one of {VALID_RFS}.")

    layers: List[nn.Module] = []
    if kernel_type == "square":
        pad = rf // 2
        layers.append(_conv2d_bn(channels, channels, kernel_size=rf, padding=pad, groups=channels))
    elif kernel_type == "strip":
        pad = rf // 2
        c1 = nn.Conv2d(channels, channels, kernel_size=(1, rf), padding=(0, pad), groups=channels, bias=False)
        c2 = nn.Conv2d(channels, channels, kernel_size=(rf, 1), padding=(pad, 0), groups=channels, bias=False)
        nn.init.xavier_uniform_(c1.weight)
        nn.init.xavier_uniform_(c2.weight)
        layers.extend([c1, c2, nn.BatchNorm2d(channels)])
    elif kernel_type == "dilated3x3":
        sched = DILATED_3X3_SCHEDULES[rf]
        for idx, d in enumerate(sched):
            layers.append(_conv2d_bn(channels, channels, kernel_size=3, padding=d, dilation=d, groups=channels))
            if idx < len(sched) - 1:
                layers.append(nn.SiLU(inplace=True))

    return nn.Sequential(*layers)


class LKP(nn.Module):
    """
    Exact Large-Kernel Perception (LKP) from THU-MIG/lsnet (CVPR 2025):
      x = act(cv3(cv2(act(cv1(x)))))
      w = GroupNorm(cv4(x))   # Signed weights (positive & negative!) per 3x3 group — NO Softmax blur!
    """

    def __init__(
        self,
        dim: int,
        lks: int = 7,
        sks: int = 3,
        group_chs: int = 8,
        kernel_type: str = "square",
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.sks = int(sks)
        self.group_chs = int(group_chs)
        assert self.dim % self.group_chs == 0, f"dim={dim} must be divisible by group_chs={group_chs}"
        self.num_groups = self.dim // self.group_chs
        mid = max(16, self.dim // 2)

        self.cv1 = _conv2d_bn(self.dim, mid, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.cv2 = _build_lkp_spatial(mid, kernel_type=kernel_type, rf=lks)
        self.cv3 = _conv2d_bn(mid, mid, kernel_size=1)

        out_w_chs = (self.sks * self.sks) * self.num_groups
        self.cv4 = nn.Conv2d(mid, out_w_chs, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.cv4.weight)
        nn.init.zeros_(self.cv4.bias)

        # Official LSNet GroupNorm over each 3x3 kernel group (allows signed sharpening + smoothing weights)
        self.norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=out_w_chs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.cv3(self.cv2(self.act(self.cv1(x)))))
        w = self.norm(self.cv4(x))
        b, _, h, width = w.shape
        return w.view(b, self.num_groups, self.sks * self.sks, h, width)


class LSConv(nn.Module):
    """
    Exact official THU-MIG/lsnet LSConv ('See Large, Focus Small', CVPR 2025) with Xavier init:
      - Full (use_ska=True):   out = BN(SKA(x, LKP(x))) + x   (NO redundant out_conv 1x1!)
      - LKP-Only (use_ska=False): ablation bypassing SKA:
          out = BN(cv_out(act(cv3(cv2(act(cv1(x))))))) + x
    """

    def __init__(
        self,
        channels: int,
        kernel_type: str = "square",
        rf: int = 7,
        group_chs: int = 8,
        use_ska: bool = True,
        residual: bool = True,
        residual_init_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_type = str(kernel_type)
        self.rf = int(rf)
        self.use_ska = bool(use_ska)
        self.residual = bool(residual)
        self.group_chs = int(group_chs)
        self.num_groups = self.channels // self.group_chs

        if self.use_ska:
            self.lkp = LKP(
                dim=self.channels,
                lks=self.rf,
                sks=3,
                group_chs=self.group_chs,
                kernel_type=self.kernel_type,
            )
            self.lkp_only_net = None
        else:
            mid = max(16, self.channels // 2)
            self.lkp = None
            out_proj = nn.Conv2d(mid, self.channels, kernel_size=1, bias=False)
            nn.init.xavier_uniform_(out_proj.weight)
            self.lkp_only_net = nn.Sequential(
                _conv2d_bn(self.channels, mid, kernel_size=1),
                nn.SiLU(inplace=True),
                _build_lkp_spatial(mid, kernel_type=self.kernel_type, rf=self.rf),
                _conv2d_bn(mid, mid, kernel_size=1),
                nn.SiLU(inplace=True),
                out_proj,
            )

        self.bn = nn.BatchNorm2d(self.channels)
        with torch.no_grad():
            if self.residual:
                self.bn.weight.fill_(float(residual_init_gamma))
            else:
                self.bn.weight.fill_(1.0)
            self.bn.bias.zero_()

        self.out_act = nn.Identity() if self.residual else nn.SiLU(inplace=True)

    @torch.no_grad()
    def get_stats(self) -> Dict[str, float]:
        return {
            "out_bn_gamma_abs_mean": round(float(self.bn.weight.abs().mean().item()), 4),
        }

    def _ska_forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        b, c, h, width = x.shape
        # Exact mathematical equivalent of LSNet Triton SKA (3x3 grouped dynamic convolution)
        x_unf = F.unfold(x, kernel_size=3, padding=1).view(b, self.num_groups, self.group_chs, 9, h * width)
        w_flat = w.view(b, self.num_groups, 1, 9, h * width)
        return (x_unf * w_flat).sum(dim=3).reshape(b, c, h, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_ska and self.lkp is not None:
            w = self.lkp(x)
            y = self.bn(self._ska_forward(x, w)) + x
        else:
            assert self.lkp_only_net is not None
            y = self.bn(self.lkp_only_net(x)) + x
        return self.out_act(y)


def attach_lsconv_to_mobilevit(
    model: nn.Module,
    placement: str = "local_residual",
    kernel_type: str = "square",
    rf: int = 7,
    use_ska: bool = True,
    stages: Sequence[int] = (2, 3, 4),
    residual_init_gamma: float = 0.0,
) -> Dict[str, LSConv]:
    """
    Install exact LSConv into timm MobileViT-XXS stages[2, 3, 4] cleanly without altering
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
