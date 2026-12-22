
from uniembed import ImageEmbedder

DATASET_PATH = "dataset"

embedder = ImageEmbedder(
    model_name="ViT-B-32-quickgelu",
    encoder_type="clip",
    pretrained="openai",
    device="auto",
    normalize=True
)

X, y = embedder.extract(
    DATASET_PATH,
    batch_size=32
)

print("Embedding shape:", X.shape)
print("Label shape:", y.shape)

embedder.save("output/clip")
