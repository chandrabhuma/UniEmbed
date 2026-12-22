
import torch
from transformers import AutoConfig, AutoImageProcessor, AutoModel
from ..base import BaseEncoder
from ..device import resolve_device

class HFImageTransform:

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        return self.processor(
            images=image,
            return_tensors="pt"
        )["pixel_values"].squeeze(0)


class DINOEncoder(BaseEncoder):

    def __init__(
        self,
        model_name="facebook/dinov2-base",
        pretrained=True,
        device="auto",
        pooling="cls"
    ):

        if pooling not in ("cls", "mean"):
            raise ValueError(
                "Pooling must be either 'cls' or 'mean'."
            )

        self.model_name = model_name
        self.pretrained = pretrained
        self.pooling = pooling
        self.device = resolve_device(device)

        self.model = None
        self.processor = None
        self.transform = None
        self.embedding_dimension = None
        self.data_config = None

        self.load_model()
        self.preprocess()

    def load_model(self):

        self.processor = AutoImageProcessor.from_pretrained(
            self.model_name
        )

        if self.pretrained:
            self.model = AutoModel.from_pretrained(
                self.model_name
            )
        else:
            config = AutoConfig.from_pretrained(
                self.model_name
            )
            self.model = AutoModel.from_config(config)

        self.model = self.model.to(self.device)
        self.model.eval()

        self.embedding_dimension = self.model.config.hidden_size    
    def preprocess(self):

        self.transform = HFImageTransform(self.processor)

        self.data_config = {
            "model_name": self.model_name,
            "processor": type(self.processor).__name__,
            "pooling": self.pooling
        }

    def encode(self, images):

        images = images.to(self.device, non_blocking=True)

        outputs = self.model(pixel_values=images)

        tokens = outputs.last_hidden_state

        if self.pooling == "cls":
            features = tokens[:, 0, :]

        elif self.pooling == "mean":
            features = tokens[:, 1:, :].mean(dim=1)

        if not isinstance(features, torch.Tensor):
            raise TypeError(
                "DINO encoder did not return a tensor."
            )

        if features.ndim != 2:
            raise ValueError(
                "DINO embeddings must be a 2D tensor."
            )

        return features
