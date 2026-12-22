
import importlib.util
import numpy as np
import pytest

from uniembed.registry import EncoderRegistry
from uniembed.models import list_models
from uniembed.storage import (
    save_embedding_bundle,
    load_embedding_bundle
)


def test_encoder_registry():

    available = EncoderRegistry.available()

    assert "timm" in available
    assert "clip" in available
    assert "dino" in available


@pytest.mark.parametrize(
    "encoder_type,dependency",
    [
        ("timm", "timm"),
        ("clip", "open_clip"),
        ("dino", None)
    ]
)
def test_model_discovery(encoder_type, dependency):

    if dependency and importlib.util.find_spec(dependency) is None:
        pytest.skip(f"{dependency} is not installed.")

    models = list_models(
        encoder_type=encoder_type,
        limit=5
    )

    assert len(models) > 0


def test_invalid_encoder():

    with pytest.raises(ValueError):
        EncoderRegistry.get("invalid_encoder")


def test_storage_roundtrip(tmp_path):

    X = np.random.rand(100, 512).astype(np.float32)
    y = np.random.randint(0, 4, size=100)

    class_names = [
        "Class_A",
        "Class_B",
        "Class_C",
        "Class_D"
    ]

    image_paths = [
        f"image_{i}.jpg" for i in range(100)
    ]

    metadata = {
        "encoder_type": "clip",
        "model_name": "ViT-B-32",
        "embedding_dimension": 512
    }

    save_embedding_bundle(
        X=X,
        y=y,
        class_names=class_names,
        image_paths=image_paths,
        metadata=metadata,
        output_dir=str(tmp_path)
    )

    loaded = load_embedding_bundle(str(tmp_path))

    assert np.array_equal(loaded["X"], X)
    assert np.array_equal(loaded["y"], y)
    assert loaded["class_names"] == class_names
    assert loaded["image_paths"] == image_paths
    assert loaded["metadata"] == metadata
