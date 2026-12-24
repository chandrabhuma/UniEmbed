# UniEmbed

### 🚀 A Unified Framework for Image Embedding Extraction

# UniEmbed

### 🚀 A Unified Framework for Image Embedding Extraction

<p align="center">
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python 3.10+"/>
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.0+"/>
  </a>
  <a href="https://github.com/chandrabhuma/UniEmbed">
    <img src="https://img.shields.io/badge/Encoders-TIMM%20%7C%20CLIP%20%7C%20DINOv2-6f42c1" alt="Supported Encoders"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"/>
  </a>
  <img src="https://img.shields.io/badge/Version-0.1.0-orange" alt="Version 0.1.0"/>
</p>
**UniEmbed** is a unified Python framework for extracting image embeddings from diverse pretrained deep learning vision encoders through a common, simple, and extensible API.

It integrates CNN architectures, Vision Transformers, vision-language models, and self-supervised visual encoders into a single framework, allowing researchers and developers to generate meaningful image representations without implementing model-specific feature extraction pipelines.

Whether you are working with conventional image classification, transfer learning, representation learning, or downstream machine learning, UniEmbed provides a consistent interface for obtaining image embeddings.

---
## ✨ Key Features

- 🔗 **Unified API:** A common interface for extracting embeddings from multiple vision encoder families.
- 🧠 **Multiple Encoder Families:** Supports TIMM, OpenCLIP, and DINOv2.
- ⚡ **GPU and CPU Support:** Automatic device selection with CUDA support.
- 🖼️ **Model-Specific Preprocessing:** Uses the appropriate preprocessing configuration for each encoder.
- 📐 **Flexible Embeddings:** Preserves the native embedding dimensions of individual models.
- 🎯 **L2 Normalization:** Optional normalization of extracted feature vectors.
- 🔬 **Configurable Pooling:** Supports CLS-token and mean-patch pooling for DINOv2.
- 🔍 **Model Discovery:** Explore available model architectures and pretrained weights.
- 🏷️ **Pretrained Checkpoint Discovery:** List available OpenCLIP pretrained tags and explicitly select the desired checkpoint.
- 📊 **Model Inspection:** Retrieve model configuration and embedding dimensionality.
- 💾 **Embedding Storage:** Save embeddings, labels, class names, image paths, and metadata.
- 🔄 **Downstream Compatibility:** Integrates with traditional machine learning classifiers and other analysis pipelines.
- 🧩 **Lazy Dependency Loading:** Loads optional encoder frameworks when required.

## 🧩 Supported Encoder Families

UniEmbed currently integrates three major pretrained vision encoder ecosystems.

| Encoder family                | Framework                 | Example architectures                 |
| ----------------------------- | ------------------------- | ------------------------------------- |
| CNNs and Vision Transformers  | TIMM                      | ResNet50, EfficientNet, ConvNeXt, ViT |
| Vision-Language Models        | OpenCLIP                  | ViT-B-32, ViT-L-14                    |
| Self-Supervised Vision Models | Hugging Face Transformers | DINOv2-Small, Base, Large             |

**Important:** The embedding dimension depends on the selected architecture. UniEmbed does not force different encoders into a common dimensionality.

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/chandrabhuma/UniEmbed.git
cd UniEmbed
```

### 2. Install PyTorch

Install PyTorch and Torchvision with the appropriate CPU or CUDA configuration for your system.

Refer to the official installation instructions:

[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

### 3. Install UniEmbed

Install the encoder family you intend to use.

**TIMM encoders**

```bash
pip install -e ".[timm]"
```

**CLIP / OpenCLIP encoders**

```bash
pip install -e ".[clip]"
```

**DINOv2 encoders**

```bash
pip install -e ".[dino]"
```

**Install all supported encoder dependencies**

```bash
pip install -e ".[all]"
```

For development and testing:

```bash
pip install -e ".[all,dev]"
```

The `requirements.txt` file contains the core dependencies. Encoder-specific frameworks are installed through optional extras.

---

## 🚀 Quick Start

UniEmbed expects an image dataset organized into class-specific directories, following the `torchvision.datasets.ImageFolder` convention.

### Dataset organization

```text
dataset/
│
├── class_1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── image3.jpg
│
├── class_2/
│   ├── image1.jpg
│   └── image2.jpg
│
└── class_3/
    ├── image1.jpg
    └── image2.jpg
```

### Extract embeddings using TIMM

```python
from uniembed import ImageEmbedder

# Initialize the embedding extractor
embedder = ImageEmbedder(
    model_name="resnet50",
    encoder_type="timm",
    pretrained=True,
    device="auto"
)

# Extract image embeddings
X, y = embedder.extract(
    dataset_path="dataset",
    batch_size=32
)

print("Embedding shape:", X.shape)
print("Labels shape:", y.shape)
print("Classes:", embedder.class_names)
```

The returned variables are:

- `X`: Image embedding matrix with shape `(N, D)`.
- `y`: Integer-encoded class labels with shape `(N,)`.
- `class_names`: Names of the dataset classes.
- `image_paths`: Paths of the corresponding input images.

Here, `N` denotes the number of images and `D` denotes the embedding dimension.

---

## 🖼️ Using Different Encoders

### 1. TIMM

TIMM provides a large collection of pretrained CNN and Vision Transformer architectures.

```python
from uniembed import ImageEmbedder

embedder = ImageEmbedder(
    model_name="resnet50",
    encoder_type="timm",
    pretrained=True,
    device="auto"
)

X, y = embedder.extract("dataset", batch_size=32)

print("TIMM embeddings:", X.shape)
```

Other examples include:

- `efficientnet_b0`
- `convnext_tiny`
- `vit_base_patch16_224`

### 2. CLIP / OpenCLIP

CLIP image encoders provide image representations learned through image-text contrastive training. UniEmbed supports automatic pretrained weight selection as well as explicit pretrained-tag specification.

```python
from uniembed import ImageEmbedder

embedder = ImageEmbedder(
    model_name="ViT-B-32-quickgelu",
    encoder_type="clip",
    pretrained=True,
    device="auto",
    normalize=True
)

X, y = embedder.extract("dataset", batch_size=32)

print("CLIP embeddings:", X.shape)
```

**Automatic pretrained-tag selection:** When `pretrained=True`, UniEmbed automatically selects an available pretrained tag. It prioritizes `openai` when available; otherwise, it selects the first available tag.

**Explicit pretrained-tag selection:** Use `pretrained_tag` to specify a particular OpenCLIP weight tag.

```python
embedder = ImageEmbedder(
    model_name="ViT-H-14-378-quickgelu",
    encoder_type="clip",
    pretrained=True,
    pretrained_tag="dfn5b",
    device="auto",
    normalize=True
)
```

The `pretrained_tag` argument is optional and applies only to CLIP encoders. If omitted, automatic selection is used. Set `pretrained=False` to initialize the model without pretrained weights.




### 3. DINOv2

DINOv2 provides self-supervised visual representations that can be used for image classification and other downstream tasks.

```python
from uniembed import ImageEmbedder

embedder = ImageEmbedder(
    model_name="facebook/dinov2-base",
    encoder_type="dino",
    pretrained=True,
    pooling="cls",
    normalize=True,
    device="auto"
)

X, y = embedder.extract("dataset", batch_size=16)

print("DINOv2 embeddings:", X.shape)
```

#### DINOv2 pooling strategies

UniEmbed supports two pooling strategies:

| Strategy | Description                                                                    |
| -------- | ------------------------------------------------------------------------------ |
| `cls`    | Uses the CLS token representation.                                             |
| `mean`   | Computes the mean of the patch-token representations, excluding the CLS token. |

Example:

```python
embedder = ImageEmbedder(
    model_name="facebook/dinov2-base",
    encoder_type="dino",
    pretrained=True,
    pooling="mean",
    device="auto"
)
```

---

## 🔍 Model Discovery

UniEmbed provides model discovery utilities to explore available encoder architectures.

### List TIMM models

```python
from uniembed import list_models

models = list_models(
    encoder_type="timm",
    keyword="resnet"
)

print(models)
```

### List OpenCLIP architectures

```python
models = list_models(
    encoder_type="clip"
)

print(models)
```

### List DINOv2 model identifiers

```python
models = list_models(
    encoder_type="dino"
)

print(models)
```

---

## 🏷️ Pretrained Weight Discovery

UniEmbed provides utilities to explore available pretrained weights and checkpoint configurations for supported encoder architectures.

**1. Discover pretrained weights**

Use `list_pretrained_weights()` to explore available architecture and pretrained-weight combinations.

```python
from uniembed import list_pretrained_weights

weights = list_pretrained_weights(
    encoder_type="clip",
    model_name="ViT-B-32-quickgelu"
)

print(weights)
```

**2. Discover OpenCLIP pretrained tags**

Use `list_pretrained_tags()` to retrieve all available pretrained tags for a specific OpenCLIP architecture.

```python
from uniembed import list_pretrained_tags

tags = list_pretrained_tags("ViT-B-32-quickgelu")

print("Available pretrained tags:", tags)
```

**3. Select a specific pretrained checkpoint**

After inspecting the available tags, select the desired checkpoint using `pretrained_tag` in `ImageEmbedder`.

```python
from uniembed import ImageEmbedder

embedder = ImageEmbedder(
    model_name="ViT-B-32-quickgelu",
    encoder_type="clip",
    pretrained=True,
    pretrained_tag="metaclip_400m",
    device="auto",
    normalize=True
)
```

Only the selected checkpoint is downloaded when the model is loaded. Listing available pretrained weights or tags does not download model checkpoints.
## 🔬 Model Inspection

Inspect a model before extracting embeddings.

```python
from uniembed import inspect_model

info = inspect_model(
    model_name="resnet50",
    encoder_type="timm"
)

print(info)
```

The inspection utility provides information such as:

- Encoder family.
- Model name.
- Embedding dimension.
- Selected computational device.
- Preprocessing configuration.
- Model-specific pooling information, where applicable.

Note that model inspection may load pretrained weights.

---

## 📐 Embedding Normalization

UniEmbed supports optional L2 normalization of extracted image embeddings.

Enable normalization during initialization:

```python
embedder = ImageEmbedder(
    model_name="resnet50",
    encoder_type="timm",
    normalize=True
)
```

When enabled, each embedding vector is normalized to unit L2 norm.

By default, normalization is disabled.

---

## 💾 Saving and Loading Embeddings

After extracting embeddings, save the complete embedding bundle:

```python
embedder.save("output/resnet50")
```

The output directory contains:

```text
output/
└── resnet50/
    ├── embeddings.npy
    ├── labels.npy
    ├── class_names.json
    ├── image_paths.json
    └── metadata.json
```

Load the saved embedding bundle:

```python
from uniembed import load_embedding_bundle

data = load_embedding_bundle("output/resnet50")

X = data["X"]
y = data["y"]

class_names = data["class_names"]
image_paths = data["image_paths"]
metadata = data["metadata"]

print("Embedding shape:", X.shape)
print("Number of classes:", len(class_names))
```

This allows embeddings to be extracted once and reused across multiple downstream experiments without repeatedly loading the vision encoder.

---

## 📊 Downstream Machine Learning

The extracted embeddings can be used as input features for conventional machine learning algorithms.

Potential applications include:

- Support Vector Machines (SVM).
- Random Forest.
- Logistic Regression.
- K-Nearest Neighbors (KNN).
- Gradient Boosting.
- Other classification and clustering algorithms.

### Example: SVM classification

```python
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Split the extracted embeddings
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train an SVM classifier
classifier = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

classifier.fit(X_train, y_train)

# Evaluate
predictions = classifier.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))
```

The same downstream classifier can be used to compare embeddings generated by different pretrained encoders.

---

## 🧪 Testing

UniEmbed includes a test suite for validating core functionality.

Run the tests using:

```bash
python -m pytest tests/ -v
```

---

## 📁 Project Structure

```text
UniEmbed/
│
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
│   │
│   └── encoders/
│       ├── __init__.py
│       ├── timm_encoder.py
│       ├── clip_encoder.py
│       └── dino_encoder.py
│
├── examples/
│   ├── timm_example.py
│   ├── clip_example.py
│   ├── dino_example.py
│   └── compare_encoders.py
│
├── tests/
│   └── test_core.py
│
├── pyproject.toml
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

## ⚙️ Requirements

- Python 3.10 or later.
- PyTorch 2.0 or later.
- Torchvision 0.15 or later.
- NumPy 1.24 or later.
- tqdm 4.65 or later.

Optional encoder dependencies:

- TIMM 1.0 or later.
- OpenCLIP 2.20 or later.
- Transformers 4.40 or later.

---

## 📜 License

UniEmbed is released under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

UniEmbed builds upon the excellent open-source contributions of the following projects and communities:

- [PyTorch](https://pytorch.org/)
- [Torchvision](https://pytorch.org/vision/)
- [TIMM](https://github.com/huggingface/pytorch-image-models)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)

We acknowledge the developers and research communities behind these frameworks and pretrained vision models.

---

## 🤝 Contributing

Contributions, suggestions, bug reports, and improvements are welcome.

If you find UniEmbed useful or would like to contribute, feel free to open an issue or submit a pull request.

---

<p align="center">
  <h3>🚀 UniEmbed</h3>
  <b>One Interface. Multiple Vision Encoders. Unified Image Representations.</b>
</p>

<p align="center">
  ⭐ If you find this project useful, please consider starring the repository!
</p>

<p align="center">
  <a href="https://github.com/chandrabhuma/UniEmbed">
    <img src="https://img.shields.io/badge/GitHub-UniEmbed-black?logo=github" alt="UniEmbed GitHub Repository"/>
  </a>
</p>

<p align="center">
  <a href="https://github.com/chandrabhuma/UniEmbed/issues">Report an Issue</a> ·
  <a href="https://github.com/chandrabhuma/UniEmbed">Explore Repository</a>
</p>

**GitHub Repository:** [https://github.com/chandrabhuma/UniEmbed](https://github.com/chandrabhuma/UniEmbed)
