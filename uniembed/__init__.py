from .extractor import ImageEmbedder
from .models import list_models, list_pretrained_weights
from .storage import load_embedding_bundle
from .inspection import inspect_model

__version__ = "0.1.0"

__all__ = [
    "ImageEmbedder",
    "list_models",
    "list_pretrained_weights",
    "load_embedding_bundle",
    "inspect_model"
]
