
import torch
import open_clip

from ..base import BaseEncoder
from ..device import resolve_device


class CLIPEncoder(BaseEncoder):
    """
    OpenCLIP-based pretrained image encoder.

    Extracts projected image embeddings using encode_image().
    """

    def __init__(
        self,
        model_name="ViT-B-32",
        pretrained="openai",
        device="auto"
    ):

        self.model_name = model_name
        self.pretrained = pretrained
        self.device = resolve_device(device)

        self.model = None
        self.transform = None
        self.embedding_dimension = None
        self.data_config = None

        self.load_model()
        self.preprocess()

    def load_model(self):
        """Load pretrained OpenCLIP model."""

        pretrained_tag = (
            "openai" if self.pretrained is True
            else None if self.pretrained is False
            else self.pretrained
        )

        self.model, _, self._preprocess = (
            open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=pretrained_tag
            )
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        self.embedding_dimension = self.model.visual.output_dim

    def preprocess(self):
        """Use OpenCLIP's model-specific validation transform."""

        self.transform = self._preprocess

        self.data_config = {
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "preprocessing": "OpenCLIP validation transform"
        }

    def encode(self, images):
        """Extract projected CLIP image embeddings."""

        images = images.to(
            self.device,
            non_blocking=True
        )

        features = self.model.encode_image(images)

        if not isinstance(features, torch.Tensor):
            raise TypeError(
                "CLIP model did not return a tensor."
            )

        if features.ndim != 2:
            raise ValueError(
                f"Expected 2D embeddings, received {features.shape}."
            )

        return features
