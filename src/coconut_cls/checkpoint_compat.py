"""Compatibility for raw legacy weights and Baseline V1 training checkpoints."""
from collections.abc import Mapping

def unpack_checkpoint(checkpoint, image_size, classes):
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a classifier state dictionary")
    if "model_state" not in checkpoint:
        return checkpoint, False
    if checkpoint.get("model_name") != "resnet101":
        raise ValueError("Expected a ResNet101 training checkpoint")
    config = checkpoint.get("config")
    if not isinstance(config, Mapping) or config.get("size") != image_size:
        raise ValueError("Classifier checkpoint training size does not match inference size")
    if "classes" in checkpoint and tuple(checkpoint["classes"]) != tuple(classes):
        raise ValueError("Classifier class order mismatch")
    state = checkpoint["model_state"]
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Invalid model_state in classifier checkpoint")
    return state, True
