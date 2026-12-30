"""所有模型使用同一张按显示方向展开的 8 位 RGB 图。"""

import io

import numpy as np
from PIL import Image, ImageOps


def decode_image(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        # Pillow 对 16 位灰度图直接 convert("RGB") 会把高于 255 的值截成白色。
        if image.mode.startswith("I;16"):
            gray = np.asarray(image)
            image = Image.fromarray((gray >> 8).astype(np.uint8))
        if image.has_transparency_data:
            rgba = image.convert("RGBA")
            background = Image.new("RGB", image.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
        return image.convert("RGB")
