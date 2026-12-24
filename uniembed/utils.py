import open_clip


def list_pretrained_tags(model_name):
    """
    List available pretrained weight tags for an OpenCLIP model.

    Args:
        model_name (str): OpenCLIP model architecture name.

    Returns:
        list: Available pretrained weight tags.
    """
    tags = open_clip.list_pretrained_tags_by_model(model_name)

    if not tags:
        print(f"No pretrained weights found for '{model_name}'.")

    return tags