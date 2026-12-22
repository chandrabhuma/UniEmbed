
from timm.data import resolve_model_data_config, create_transform


def build_timm_transform(model):
    """
    Build the appropriate inference transform for a TIMM model.

    Parameters
    ----------
    model : torch.nn.Module
        Loaded TIMM model.

    Returns
    -------
    transform : torchvision.transforms.Compose
        Model-specific image preprocessing pipeline.

    config : dict
        Preprocessing configuration.
    """

    config = resolve_model_data_config(model)

    transform = create_transform(
        **config,
        is_training=False
    )

    return transform, config
