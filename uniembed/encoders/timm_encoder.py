
import torch
import timm

from ..base import BaseEncoder
from ..device import resolve_device
from ..preprocessing import build_timm_transform


class TimmEncoder(BaseEncoder):
    """
    TIMM-based pretrained image encoder.
    """

    def __init__(
        self,
        model_name="resnet50",
        pretrained=True,
        device="auto"
    ):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = resolve_device(device)

        self.model = None
        self.transform = None
        self.data_config = None
        self.embedding_dimension = None

        self.load_model()
        self.preprocess()

    def load_model(self):
        """Load the pretrained TIMM model."""

        self.model = timm.create_model(
            self.model_name,
            pretrained=self.pretrained,
            num_classes=0
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        self.embedding_dimension = self.model.num_features

    def preprocess(self):
        """Build model-specific preprocessing."""

        self.transform, self.data_config = build_timm_transform(
            self.model
        )

    def encode(self, images):
        """Extract pooled image embeddings."""

        images = images.to(
            self.device,
            non_blocking=True
        )

        features = self.model(images)

        if not isinstance(features, torch.Tensor):
            raise TypeError(
                "TIMM model did not return a tensor."
            )

        if features.ndim != 2:
            raise ValueError(
                f"Expected 2D pooled embeddings, "
                f"received shape {features.shape}."
            )

        return features
