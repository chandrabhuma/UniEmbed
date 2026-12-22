
from abc import ABC, abstractmethod


class BaseEncoder(ABC):
    """
    Common interface for all image encoders.
    """

    @abstractmethod
    def load_model(self):
        """Load the pretrained image encoder."""
        pass

    @abstractmethod
    def preprocess(self):
        """Create model-specific image preprocessing."""
        pass

    @abstractmethod
    def encode(self, images):
        """
        Extract pooled image embeddings.

        Parameters
        ----------
        images : torch.Tensor

        Returns
        -------
        torch.Tensor
            Shape: (batch_size, embedding_dimension)
        """
        pass
