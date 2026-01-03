from .base import BaseArchitectureHandler
from .mixtral import MixtralHandler
from .olmoe import OLMoEHandler

HANDLERS = [
    OLMoEHandler(),
    MixtralHandler(),
]

def detect_architecture(module_name: str, module, model_config=None) -> BaseArchitectureHandler:
    # detect which architecture handler can handle the given module
    for handler in HANDLERS:
        if handler.can_handle(module_name, module):
            if model_config is not None:
                handler.set_config(model_config)
            return handler

    raise ValueError(
        f"No architecture handler found for module: {module_name} "
        f"(type: {type(module).__name__})"
    )

__all__ = [
    'BaseArchitectureHandler',
    'MixtralHandler',
    'OLMoEHandler',
    'HANDLERS',
    'detect_architecture',
]