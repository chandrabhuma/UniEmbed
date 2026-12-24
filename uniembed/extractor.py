import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .base import BaseEncoder
from .registry import EncoderRegistry
from . import encoders
from .dataset import load_image_dataset
from .storage import save_embedding_bundle


class ImageEmbedder:

    
    def __init__(
        self,
        model_name="resnet50",
        encoder_type="timm",
        pretrained=True,
        device="auto",
        normalize=False,
        pooling="cls",
        pretrained_tag=None
    ):

        self.encoder_type = encoder_type
        self.normalize = normalize
        self.pretrained_tag = pretrained_tag

        if pretrained_tag is not None and encoder_type != "clip":
            raise ValueError(
                "pretrained_tag is currently supported only for CLIP encoders."
            )

        if pretrained_tag is not None and pretrained is False:
            raise ValueError(
                "Cannot specify pretrained_tag when pretrained=False."
            )
        encoder_class = EncoderRegistry.get(encoder_type)

        encoder_kwargs = {
            "model_name": model_name,
            "pretrained": pretrained,
            "device": device
        }

        if encoder_type == "clip" and pretrained_tag is not None:
            encoder_kwargs["pretrained"] = pretrained_tag

        if encoder_type == "dino":
            encoder_kwargs["pooling"] = pooling

        self.encoder = encoder_class(**encoder_kwargs)

        if not isinstance(self.encoder, BaseEncoder):
            raise TypeError("Encoder must inherit from BaseEncoder.")

        self.model_name = model_name
        self.device = self.encoder.device
        self.embedding_dimension = self.encoder.embedding_dimension

        self.X = None
        self.y = None
        self.class_names = None
        self.image_paths = None

        print(f"Encoder family: {self.encoder_type}")
        print(f"Model: {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Embedding dimension: {self.embedding_dimension}")
        print(f"L2 normalization: {self.normalize}")
        if self.encoder_type == "clip":
            print(
                f"Pretrained tag: "
                f"{getattr(self.encoder, 'selected_pretrained_tag', None)}"
            )
 
    def extract(self, dataset_path, batch_size=32, num_workers=2):

        dataset = load_image_dataset(
            dataset_path,
            transform=self.encoder.transform
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda")
        )

        all_embeddings = []
        all_labels = []

        with torch.inference_mode():

            for images, labels in tqdm(
                loader, desc="Extracting embeddings"
            ):

                features = self.encoder.encode(images)

                if self.normalize:
                    features = torch.nn.functional.normalize(
                        features, p=2, dim=1
                    )

                all_embeddings.append(features.cpu().numpy())
                all_labels.append(labels.numpy())

        self.X = np.concatenate(
            all_embeddings, axis=0
        ).astype(np.float32)

        self.y = np.concatenate(all_labels, axis=0)

        self.class_names = dataset.classes
        self.image_paths = [
            path for path, _ in dataset.samples
        ]

        print("\nExtraction completed.")
        print("Embedding shape:", self.X.shape)
        print("Labels shape:", self.y.shape)
        print("Images:", len(self.image_paths))

        return self.X, self.y

    def save(self, output_dir):

        if self.X is None:
            raise RuntimeError(
                "Extract embeddings before saving."
            )

        metadata = {
            "encoder_type": self.encoder_type,
            "model_name": self.model_name,
            "pretrained_tag": getattr(
                self.encoder, "selected_pretrained_tag", None
            ),
            "embedding_dimension": self.embedding_dimension,
            "number_of_images": len(self.y),
            "number_of_classes": len(self.class_names),
            "device": str(self.device),
            "normalize": self.normalize,
            "preprocessing": getattr(
                self.encoder, "data_config", None
            )
} 
        save_embedding_bundle(
            X=self.X,
            y=self.y,
            class_names=self.class_names,
            image_paths=self.image_paths,
            metadata=metadata,
            output_dir=output_dir
        )
