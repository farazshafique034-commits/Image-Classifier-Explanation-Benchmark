"""Shared image preprocessing for Project 19."""

from pathlib import Path

from PIL import Image, ImageOps


RESIZE_SHORT_EDGE = 256
CROP_SIZE = 224


def load_rgb(path: Path) -> Image.Image:
    """Decode RGB pixels and apply the orientation recorded in the file."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def model_crop(image: Image.Image) -> Image.Image:
    """Resize the short edge, then take the centered 224 × 224 crop."""
    width, height = image.size
    if width <= height:
        size = (RESIZE_SHORT_EDGE, height * RESIZE_SHORT_EDGE // width)
    else:
        size = (width * RESIZE_SHORT_EDGE // height, RESIZE_SHORT_EDGE)

    resized = image.resize(size, resample=Image.Resampling.BILINEAR)
    left = (resized.width - CROP_SIZE) // 2
    top = (resized.height - CROP_SIZE) // 2
    return resized.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
