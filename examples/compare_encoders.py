
import torch
from uniembed import ImageEmbedder

DATASET_PATH = "dataset"

models = [
    {
        "name": "ResNet50",
        "model_name": "resnet50",
        "encoder_type": "timm",
        "pretrained": True
    },
    {
        "name": "CLIP",
        "model_name": "ViT-B-32-quickgelu",
        "encoder_type": "clip",
        "pretrained": "openai"
    },
    {
        "name": "DINOv2",
        "model_name": "facebook/dinov2-base",
        "encoder_type": "dino",
        "pretrained": True
    }
]

results = {}

for config in models:

    print("\n" + "=" * 60)
    print("Encoder:", config["name"])
    print("=" * 60)

    embedder = ImageEmbedder(
        model_name=config["model_name"],
        encoder_type=config["encoder_type"],
        pretrained=config["pretrained"],
        device="auto",
        normalize=True
    )

    X, y = embedder.extract(
        DATASET_PATH,
        batch_size=16
    )

    embedder.save(
        f"output/{config['name'].lower()}"
    )

    results[config["name"]] = {
        "embedding_shape": X.shape,
        "number_of_images": len(y),
        "embedding_dimension": X.shape[1]
    }

    del embedder

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\n\nFINAL COMPARISON")
print("=" * 60)

for name, info in results.items():
    print(f"\n{name}")
    for key, value in info.items():
        print(f"{key}: {value}")

print("\nAll encoder extractions completed.")
