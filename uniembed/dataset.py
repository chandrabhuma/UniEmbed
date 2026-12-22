
import os
from torchvision import datasets


def load_image_dataset(dataset_path, transform=None):
    """
    Load an image classification dataset using ImageFolder.

    Expected structure:
        dataset_path/
            class_1/
                image1.jpg
                image2.jpg
            class_2/
                image3.jpg
                image4.jpg

    Parameters
    ----------
    dataset_path : str
        Root directory of the image dataset.

    transform : callable, optional
        Image preprocessing transformation.

    Returns
    -------
    dataset : torchvision.datasets.ImageFolder
        Loaded image dataset.
    """

    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}"
        )

    dataset = datasets.ImageFolder(
        root=dataset_path,
        transform=transform
    )

    if len(dataset) == 0:
        raise ValueError("The dataset contains no images.")

    print(f"Number of images : {len(dataset)}")
    print(f"Number of classes: {len(dataset.classes)}")
    print(f"Class names      : {dataset.classes}")

    return dataset
