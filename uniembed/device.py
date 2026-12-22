
import torch


def resolve_device(device="auto"):
    """
    Resolve the computation device.

    Parameters
    ----------
    device : str
        "auto", "cpu", "cuda", or "cuda:0".

    Returns
    -------
    torch.device
        Selected computation device.
    """

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but no CUDA-enabled GPU is available."
        )

    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA devices are currently supported.")

    return device
