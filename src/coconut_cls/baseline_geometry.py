"""Shared geometry for baseline training and future inference. RGB, Lanczos, pad 114."""
from PIL import Image

PADDING_RGB = (114, 114, 114)


def letterbox_geometry(width, height, size):
    if min(width, height, size) <= 0:
        raise ValueError("Invalid image dimensions")
    ratio = min(size / width, size / height)
    nw = max(1, min(size, round(width * ratio)))
    nh = max(1, min(size, round(height * ratio)))
    return dict(source_width=width, source_height=height, target_size=size,
                scaled_width=nw, scaled_height=nh, pad_left=(size-nw)//2,
                pad_top=(size-nh)//2, scale_x=nw/width, scale_y=nh/height)


def letterbox_image(image, size):
    image = image.convert("RGB")
    g = letterbox_geometry(*image.size, size)
    shape = (g["scaled_width"], g["scaled_height"])
    if image.size != shape:
        image = image.resize(shape, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), PADDING_RGB)
    canvas.paste(image, (g["pad_left"], g["pad_top"]))
    return canvas, g


