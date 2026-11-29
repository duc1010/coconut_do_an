"""Compatibility for raw legacy weights and Baseline V1 training checkpoints."""
from collections.abc import Mapping

def unpack_checkpoint(checkpoint, image_size, classes, model_name="resnet101"):
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a classifier state dictionary")
    if "model_state" not in checkpoint:
        if model_name != "resnet101":
            raise ValueError("MobileNetV2 requires the baseline training checkpoint with metadata")
        return checkpoint, False
    if checkpoint.get("model_name") != model_name:
        raise ValueError(f"Expected a {model_name} training checkpoint")
    config = checkpoint.get("config")
    if not isinstance(config, Mapping) or config.get("size") != image_size:
        raise ValueError("Classifier checkpoint training size does not match inference size")
    if "classes" in checkpoint and tuple(checkpoint["classes"]) != tuple(classes):
        raise ValueError("Classifier class order mismatch")
    state = checkpoint["model_state"]
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Invalid model_state in classifier checkpoint")
    return state, True
