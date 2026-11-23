import os
import importlib
from src.logger import logging
from .base_model import BaseModel

MODELS_REGISTRY = {}

def register_model(model_name: str):
    """Decorator to register model classes."""
    def decorator(cls):
        if not issubclass(cls, BaseModel):
            raise TypeError(f"Class {cls.__name__} must inherit from BaseModel.")
        MODELS_REGISTRY[model_name] = cls()
        logging.info(f"Registered model: {model_name}")
        return cls
    return decorator

# Dynamically import all modules in this directory to trigger registration
current_dir = os.path.dirname(__file__)
for filename in os.listdir(current_dir):
    if filename.endswith(".py") and not filename.startswith(("__", "base_")):
        module_name = filename[:-3]
        importlib.import_module(f"src.models.{module_name}")
