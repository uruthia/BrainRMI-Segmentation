"""Architectures that segmentation_models_pytorch does not offer: Attention U-Net, TransUNet and UNETR (2D).

All three map (B, C, H, W) images to (B, classes, H, W) raw logits, like the smp models.
The two transformer models expose `bottleneck`, the default Grad-CAM layer (see gradcam.get_target_layer).
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn.functional as F
from torch import nn

VIT_WEIGHTS = {  # architecture -> timm model (weights pretrained on ImageNet-21k)
    "TransUNet": "vit_base_r50_s16_224.orig_in21k",  # R50-ViT-B/16 hybrid, as in the TransUNet paper
    "UNETR": "vit_base_patch16_224.augreg_in21k",    # plain ViT-B/16
}


def conv_bn_relu(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
                         nn.ReLU(inplace=True))


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al. 2018): scales each skip pixel by a weight in [0, 1]
    computed from the skip features and the decoder features (the gating signal) at the same position."""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.skip = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(F.relu(self.gate(gate) + self.skip(skip)))
        return skip * alpha


class DecoderBlock(nn.Module):
    """x2 upsampling, then the (optionally gated) skip features are concatenated, then two 3x3 conv blocks."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, gated: bool = False, mode: str = "nearest"):
        super().__init__()
        self.mode = mode
        self.attention = AttentionGate(in_ch, skip_ch, max(skip_ch // 2, 1)) if gated and skip_ch else None
        self.conv = nn.Sequential(conv_bn_relu(in_ch + skip_ch, out_ch), conv_bn_relu(out_ch, out_ch))

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode=self.mode)
        if skip is not None:
            if self.attention is not None:
                skip = self.attention(x, skip)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AttentionUnet(nn.Module):
    """U-Net with an smp encoder (e.g. ResNet34) and an attention gate on every skip connection.

    Same encoder and decoder widths as smp.Unet, so the comparison with it isolates the gates.
    """

    def __init__(self, encoder: str = "resnet34", encoder_weights: str | None = "imagenet",
                 in_channels: int = 3, classes: int = 1, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(encoder, in_channels=in_channels, depth=5, weights=encoder_weights)
        skips = list(self.encoder.out_channels[1:-1][::-1]) + [0]  # 1/16 ... 1/2, nothing at full size
        ins = [self.encoder.out_channels[-1], *decoder_channels[:-1]]
        self.decoder = nn.ModuleList(DecoderBlock(i, s, o, gated=True)
                                     for i, s, o in zip(ins, skips, decoder_channels))
        self.head = nn.Conv2d(decoder_channels[-1], classes, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)  # [input, 1/2, 1/4, 1/8, 1/16, 1/32]
        x, skips = features[-1], features[1:-1][::-1]
        for i, block in enumerate(self.decoder):
            x = block(x, skips[i] if i < len(skips) else None)
        return self.head(x)


def _vit(name: str, pretrained: bool, img_size: int, in_channels: int) -> nn.Module:
    """timm ViT without its classification head; the position embedding is resampled to img_size."""
    return timm.create_model(name, pretrained=pretrained, img_size=img_size, in_chans=in_channels, num_classes=0)


def _tokens_to_grid(vit: nn.Module, tokens: torch.Tensor, size: int) -> torch.Tensor:
    """(B, prefix + size*size, C) transformer tokens -> (B, C, size, size) feature map (cls token dropped)."""
    tokens = tokens[:, vit.num_prefix_tokens:]
    return tokens.transpose(1, 2).reshape(tokens.shape[0], -1, size, size)


def _run_transformer(vit: nn.Module, patches: torch.Tensor) -> list[torch.Tensor]:
    """Patch embeddings (B, N, C) through the timm ViT. Returns the output of every block (the last one normed)."""
    x = vit.norm_pre(vit.patch_drop(vit._pos_embed(patches)))
    outputs = []
    for block in vit.blocks:
        x = block(x)
        outputs.append(x)
    outputs[-1] = vit.norm(x)
    return outputs


class TransUNet(nn.Module):
    """TransUNet (Chen et al. 2021): ResNet50 stem + ViT-B/16 encoder, cascaded upsampler with 3 CNN skips."""

    def __init__(self, in_channels: int = 3, classes: int = 1, img_size: int = 256, pretrained: bool = True,
                 vit_name: str = VIT_WEIGHTS["TransUNet"], decoder_channels=(256, 128, 64, 16)):
        super().__init__()
        self.vit = _vit(vit_name, pretrained, img_size, in_channels)
        self.grid = img_size // 16
        self.bottleneck = conv_bn_relu(self.vit.embed_dim, 512)
        skips = (512, 256, 64, 0)  # ResNet features at 1/8, 1/4, 1/2; nothing at full size
        ins = (512, *decoder_channels[:-1])
        self.decoder = nn.ModuleList(DecoderBlock(i, s, o, mode="bilinear")
                                     for i, s, o in zip(ins, skips, decoder_channels))
        self.head = nn.Conv2d(decoder_channels[-1], classes, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cnn = self.vit.patch_embed.backbone
        stem = cnn.stem
        half = stem.norm(stem.conv(x))                  # 64 ch, 1/2
        quarter = cnn.stages[0](stem.pool(half))        # 256 ch, 1/4
        eighth = cnn.stages[1](quarter)                 # 512 ch, 1/8
        features = cnn.norm(cnn.stages[2](eighth))      # 1024 ch, 1/16
        patches = self.vit.patch_embed.proj(features).flatten(2).transpose(1, 2)
        tokens = _run_transformer(self.vit, patches)[-1]
        x = self.bottleneck(_tokens_to_grid(self.vit, tokens, self.grid))
        for block, skip in zip(self.decoder, (eighth, quarter, half, None)):
            x = block(x, skip)
        return self.head(x)


class _Up(nn.Module):
    """2x2 transposed convolution (x2 upsampling), optionally followed by a 3x3 conv block."""

    def __init__(self, in_ch: int, out_ch: int, conv: bool = True):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = conv_bn_relu(out_ch, out_ch) if conv else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class _UnetrDecoderBlock(nn.Module):
    """Transposed-conv x2 upsampling, concatenation with the skip, two 3x3 conv blocks."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(conv_bn_relu(2 * out_ch, out_ch), conv_bn_relu(out_ch, out_ch))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([self.up(x), skip], dim=1))


class UNETR(nn.Module):
    """UNETR (Hatamizadeh et al. 2022) in 2D: a plain ViT-B/16 encoder; the outputs of blocks 3, 6, 9 and 12
    are reshaped to 1/16 maps and upsampled by transposed convolutions to 1/2, 1/4, 1/8 and 1/16 skips.

    Conv blocks use BatchNorm + ReLU, like the other models here (the paper uses residual instance-norm blocks).
    """

    def __init__(self, in_channels: int = 3, classes: int = 1, img_size: int = 256, pretrained: bool = True,
                 vit_name: str = VIT_WEIGHTS["UNETR"], feature_size: int = 16):
        super().__init__()
        self.vit = _vit(vit_name, pretrained, img_size, in_channels)
        self.grid, dim, fs = img_size // 16, self.vit.embed_dim, feature_size
        self.skip_blocks = (2, 5, 8)  # 0-based indices of blocks 3, 6 and 9
        self.enc1 = nn.Sequential(conv_bn_relu(in_channels, fs), conv_bn_relu(fs, fs))   # 1/1
        self.enc2 = nn.Sequential(_Up(dim, 2 * fs, conv=False), _Up(2 * fs, 2 * fs), _Up(2 * fs, 2 * fs))  # 1/2
        self.enc3 = nn.Sequential(_Up(dim, 4 * fs, conv=False), _Up(4 * fs, 4 * fs))      # 1/4
        self.enc4 = _Up(dim, 8 * fs, conv=False)                                          # 1/8
        self.bottleneck = nn.Identity()  # named hook point for Grad-CAM on the 1/16 transformer map
        self.dec4 = _UnetrDecoderBlock(dim, 8 * fs)     # 1/16 -> 1/8
        self.dec3 = _UnetrDecoderBlock(8 * fs, 4 * fs)  # -> 1/4
        self.dec2 = _UnetrDecoderBlock(4 * fs, 2 * fs)  # -> 1/2
        self.dec1 = _UnetrDecoderBlock(2 * fs, fs)      # -> 1/1
        self.head = nn.Conv2d(fs, classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = _run_transformer(self.vit, self.vit.patch_embed(x))
        z3, z6, z9 = (_tokens_to_grid(self.vit, outputs[i], self.grid) for i in self.skip_blocks)
        z12 = self.bottleneck(_tokens_to_grid(self.vit, outputs[-1], self.grid))
        y = self.dec4(z12, self.enc4(z9))
        y = self.dec3(y, self.enc3(z6))
        y = self.dec2(y, self.enc2(z3))
        y = self.dec1(y, self.enc1(x))
        return self.head(y)
