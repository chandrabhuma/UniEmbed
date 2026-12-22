
from ..registry import EncoderRegistry

EncoderRegistry.register_lazy(
    "timm",
    "uniembed.encoders.timm_encoder",
    "TimmEncoder"
)

EncoderRegistry.register_lazy(
    "clip",
    "uniembed.encoders.clip_encoder",
    "CLIPEncoder"
)

EncoderRegistry.register_lazy(
    "dino",
    "uniembed.encoders.dino_encoder",
    "DINOEncoder"
)

__all__ = [
    "TimmEncoder",
    "CLIPEncoder",
    "DINOEncoder"
]
