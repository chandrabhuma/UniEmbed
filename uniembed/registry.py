
import importlib


class EncoderRegistry:

    _encoders = {}
    _lazy_encoders = {}

    @classmethod
    def register(cls, name, encoder_class):

        if name in cls._encoders or name in cls._lazy_encoders:
            raise ValueError(f"Encoder '{name}' is already registered.")

        cls._encoders[name] = encoder_class

    @classmethod
    def register_lazy(cls, name, module_path, class_name):

        if name in cls._encoders or name in cls._lazy_encoders:
            raise ValueError(f"Encoder '{name}' is already registered.")

        cls._lazy_encoders[name] = (module_path, class_name)

    @classmethod
    def get(cls, name):

        if name in cls._encoders:
            return cls._encoders[name]

        if name not in cls._lazy_encoders:
            raise ValueError(
                f"Unknown encoder '{name}'. "
                f"Available encoders: {cls.available()}"
            )

        module_path, class_name = cls._lazy_encoders[name]

        try:
            module = importlib.import_module(module_path)
            encoder_class = getattr(module, class_name)

        except ImportError as error:

            packages = {
                "timm": "pip install uniembed[timm]",
                "clip": "pip install uniembed[clip]",
                "dino": "pip install uniembed[dino]"
            }

            raise ImportError(
                f"The '{name}' encoder requires an optional dependency. "
                f"Install it using: {packages[name]}"
            ) from error

        cls._encoders[name] = encoder_class

        return encoder_class

    @classmethod
    def available(cls):

        return sorted(
            set(cls._encoders) | set(cls._lazy_encoders)
        )
