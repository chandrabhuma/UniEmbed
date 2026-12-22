
from uniembed import ImageEmbedder

DATASET_PATH = "dataset"

embedder = ImageEmbedder(
    model_name="facebook/dinov2-base",
    encoder_type="dino",
    pretrained=True,
    device="auto",
    pooling="cls",
    normalize=True
)

X, y = embedder.extract(
    DATASET_PATH,
    batch_size=32
)

print("Embedding shape:", X.shape)
print("Label shape:", y.shape)

embedder.save("output/dinov2")
