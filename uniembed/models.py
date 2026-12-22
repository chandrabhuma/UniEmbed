
def list_models(
    encoder_type="timm",
    keyword=None,
    pretrained=True,
    limit=None
):

    encoder_type = encoder_type.lower()

    if encoder_type == "timm":

        import timm
        models = timm.list_models(pretrained=pretrained)

    elif encoder_type == "clip":

        import open_clip
        models = open_clip.list_models()

        models = [
            name for name in models
            if not name.upper().startswith("CLAP")
        ]

    elif encoder_type == "dino":

        models = [
            "facebook/dinov2-small",
            "facebook/dinov2-base",
            "facebook/dinov2-large",
            "facebook/dinov2-giant"
        ]

    else:
        raise ValueError(
            "Choose encoder_type from: timm, clip, dino."
        )

    if keyword:
        models = [
            name for name in models
            if keyword.lower() in name.lower()
        ]

    if limit is not None:
        models = models[:limit]

    return models


def list_pretrained_weights(
    encoder_type="clip",
    model_name=None
):

    if encoder_type.lower() != "clip":
        raise ValueError(
            "Pretrained weight discovery currently supports CLIP."
        )

    import open_clip

    configurations = open_clip.list_pretrained()

    configurations = [
        (model, tag)
        for model, tag in configurations
        if not model.upper().startswith("CLAP")
    ]

    if model_name:
        configurations = [
            (model, tag)
            for model, tag in configurations
            if model.lower() == model_name.lower()
        ]

    return configurations
