
import os
import json
import numpy as np


def save_embedding_bundle(
    X,
    y,
    class_names,
    image_paths,
    metadata,
    output_dir
):
    """Save extracted embeddings and associated information."""

    os.makedirs(output_dir, exist_ok=True)

    np.save(os.path.join(output_dir, "embeddings.npy"), X)
    np.save(os.path.join(output_dir, "labels.npy"), y)

    with open(os.path.join(output_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=4)

    with open(os.path.join(output_dir, "image_paths.json"), "w") as f:
        json.dump(image_paths, f, indent=4)

    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4, default=str)

    print(f"Embedding bundle saved to: {output_dir}")


def load_embedding_bundle(output_dir):
    """Load a previously saved embedding bundle."""

    X = np.load(os.path.join(output_dir, "embeddings.npy"))
    y = np.load(os.path.join(output_dir, "labels.npy"))

    with open(os.path.join(output_dir, "class_names.json")) as f:
        class_names = json.load(f)

    with open(os.path.join(output_dir, "image_paths.json")) as f:
        image_paths = json.load(f)

    with open(os.path.join(output_dir, "metadata.json")) as f:
        metadata = json.load(f)

    return {
        "X": X,
        "y": y,
        "class_names": class_names,
        "image_paths": image_paths,
        "metadata": metadata
    }
