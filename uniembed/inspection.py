
def inspect_model(
    model_name="resnet50",
    encoder_type="timm",
    pretrained=True,
    device="cpu",
    pooling="cls"
):
    """
    Inspect an encoder configuration.
    """

    from .registry import EncoderRegistry
    from . import encoders

    encoder_type = encoder_type.lower()

    encoder_class = EncoderRegistry.get(encoder_type)

    kwargs = {
        "model_name": model_name,
        "pretrained": pretrained,
        "device": device
    }

    if encoder_type == "dino":
        kwargs["pooling"] = pooling

    encoder = encoder_class(**kwargs)

    info = {
        "encoder_type": encoder_type,
        "model_name": model_name,
        "embedding_dimension": encoder.embedding_dimension,
        "device": str(encoder.device),
        "preprocessing": encoder.data_config
    }

    if encoder_type == "dino":
        info["pooling"] = pooling

    if encoder_type == "timm":
        info["input_size"] = encoder.data_config["input_size"]

    return info
