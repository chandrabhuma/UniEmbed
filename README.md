
# UniEmbed

### A Unified Framework for Image Embedding Extraction

UniEmbed is a Python framework for extracting image embeddings using different pretrained deep learning vision encoders through a common and simple API.

It brings together CNN-based models, Vision Transformers, vision-language models, and self-supervised visual encoders.

## Features

- Unified API for multiple vision encoder families.
- Supports TIMM, OpenCLIP, and DINOv2.
- Automatic GPU/CPU device selection.
- Model-specific image preprocessing.
- Optional L2 normalization of embeddings.
- Configurable DINOv2 pooling (CLS and mean-patch).
- Model and pretrained-weight discovery.
- Model configuration inspection.
- Saves embeddings, labels, class names, image paths, and metadata.
- Compatible with downstream machine learning classifiers.

## Supported Encoder Families

| Encoder family | Framework | Example models |
|---|---|---|
| TIMM | timm | ResNet50, EfficientNet, ViT |
| CLIP | OpenCLIP | ViT-B-32, ViT-L-14 |
| DINOv2 | Transformers | DINOv2-Small, Base, Large |

The embedding dimension depends on the selected model.

## Installation

First install PyTorch with the appropriate CPU or CUDA configuration.

Then install UniEmbed:

```bash
git clone https://github.com/chandrabhuma/UniEmbed.git
cd UniEmbed
pip install -e .
```

Alternatively, install dependencies using:

```bash
pip install -r requirements.txt
```

## Quick Start

Organize your image dataset using class-specific folders:

```text
dataset/
├── class_1/
│   ├── image1.jpg
│   └── image2.jpg
├── class_2/
│   ├── image3.jpg
│   └── image4.jpg
```

Extract embeddings using TIMM:

```python
from uniembed import ImageEmbedder

embedder = ImageEmbedder(
    model_name="resnet50",
    encoder_type="timm",
    pretrained=True,
    device="auto"
)

X, y = embedder.extract(
    dataset_path="dataset",
    batch_size=32
)

print(X.shape)
print(y.shape)
```

## Using CLIP

```python
embedder = ImageEmbedder(
    model_name="ViT-B-32-quickgelu",
    encoder_type="clip",
    pretrained="openai",
    device="auto",
    normalize=True
)

X, y = embedder.extract("dataset")
```

## Using DINOv2

```python
embedder = ImageEmbedder(
    model_name="facebook/dinov2-base",
    encoder_type="dino",
    pretrained=True,
    pooling="cls",
    normalize=True,
    device="auto"
)

X, y = embedder.extract("dataset")
```

DINOv2 supports two pooling strategies:

- `cls`: Uses the CLS token representation.
- `mean`: Averages patch-token representations.

## Model Discovery

Discover available TIMM models:

```python
from uniembed import list_models

models = list_models(
    encoder_type="timm",
    keyword="resnet"
)

print(models)
```

Discover OpenCLIP architectures:

```python
models = list_models(encoder_type="clip")
```

Discover DINOv2 model identifiers:

```python
models = list_models(encoder_type="dino")
```

## Pretrained Weight Discovery

```python
from uniembed import list_pretrained_weights

weights = list_pretrained_weights(
    encoder_type="clip",
    model_name="ViT-B-32-quickgelu"
)

print(weights)
```

## Model Inspection

Inspect the model configuration before extracting embeddings:

```python
from uniembed import inspect_model

info = inspect_model(
    model_name="resnet50",
    encoder_type="timm"
)

print(info)
```

## Embedding Normalization

L2 normalization can be enabled using:

```python
normalize=True
```

By default, normalization is disabled.

## Saving Embeddings

```python
embedder.save("output/resnet50")
```

The output directory contains:

```text
output/resnet50/
├── embeddings.npy
├── labels.npy
├── class_names.json
├── image_paths.json
└── metadata.json
```

Load the saved embeddings:

```python
from uniembed import load_embedding_bundle

data = load_embedding_bundle("output/resnet50")

X = data["X"]
y = data["y"]
class_names = data["class_names"]
image_paths = data["image_paths"]
metadata = data["metadata"]
```

## Downstream Classification

Extracted embeddings can be used with machine learning algorithms such as:

- Support Vector Machines (SVM)
- Random Forest
- Logistic Regression
- K-Nearest Neighbors
- Gradient Boosting

Example:

```python
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

classifier = SVC(kernel="rbf", C=10, gamma="scale")
classifier.fit(X_train, y_train)

predictions = classifier.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
```

## Project Structure

```text
UniEmbed/
├── uniembed/
│   ├── __init__.py
│   ├── base.py
│   ├── device.py
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── models.py
│   ├── storage.py
│   ├── extractor.py
│   ├── registry.py
│   ├── inspection.py
│   └── encoders/
│       ├── __init__.py
│       ├── timm_encoder.py
│       ├── clip_encoder.py
│       └── dino_encoder.py
├── examples/
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Testing

Run the test suite:

```bash
python -m pytest tests/ -v
```

## Requirements

- Python 3.10+
- PyTorch
- torchvision
- TIMM
- OpenCLIP
- Transformers
- NumPy
- tqdm

## License

MIT License.

## Acknowledgements

UniEmbed builds upon the excellent open-source work of the TIMM, OpenCLIP, PyTorch, and Hugging Face Transformers communities.
