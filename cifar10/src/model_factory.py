"""Time-conditioned ADM EncoderUNet guidance classifier (10.2M parameters)."""

from __future__ import annotations

import torch.nn as nn

ADM_ARCHITECTURE = "adm_encoder_unet32"


def _checkpoint_disabled(function, inputs, parameters, flag):
    # The historical guided-diffusion AttentionBlock hard-codes its custom
    # gradient-checkpoint flag to True. That autograd.Function frees its
    # context after one torch.autograd.grad call, which is incompatible with
    # taking several component gradients on the same graph (as the trainer
    # does for its gradient diagnostics). Training is fp32, so evaluate the
    # block normally.
    del parameters, flag
    return function(*inputs)


def build_guidance_model(config, freeze_backbone: bool = False) -> nn.Module:
    if config.architecture != ADM_ARCHITECTURE:
        raise ValueError(f"unsupported guidance architecture: {config.architecture}")
    if freeze_backbone or getattr(config, "freeze_backbone", False):
        raise ValueError("ADM EncoderUNet does not support backbone freezing")

    from vendor_guided_diffusion.unet import EncoderUNetModel

    # EncoderUNetModel resolves `checkpoint` from its unet module globals.
    module = __import__(EncoderUNetModel.__module__, fromlist=["checkpoint"])
    module.checkpoint = _checkpoint_disabled
    return EncoderUNetModel(
        image_size=32,
        in_channels=3,
        model_channels=64,
        out_channels=int(config.num_classes),
        num_res_blocks=2,
        attention_resolutions=(2, 4, 8),
        dropout=0.0,
        channel_mult=(1, 2, 3, 4),
        use_checkpoint=False,
        use_fp16=False,
        num_heads=1,
        num_head_channels=32,
        use_scale_shift_norm=True,
        resblock_updown=True,
        use_new_attention_order=False,
        pool="attention",
    )
