import torch
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import math

class ColorCorrect:
    """
    Color Correct node for ComfyUI - ResetLab Edition.
    Advanced color correction with smart percentile clipping.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "brightness": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 10.0,
                    "step": 0.01,
                    "display": "slider"
                }),
                "contrast": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 10.0,
                    "step": 0.01,
                    "display": "slider"
                }),
                "saturation": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 10.0,
                    "step": 0.01,
                    "display": "slider"
                }),
                "hue": ("FLOAT", {
                    "default": 0.0,
                    "min": -0.5,
                    "max": 0.5,
                    "step": 0.01,
                    "display": "slider"
                }),
                "gamma": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.1,
                    "max": 10.0,
                    "step": 0.01,
                    "display": "slider"
                }),
                "clip": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 0.5,
                    "step": 0.001,
                    "display": "slider"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "color_correct"
    CATEGORY = "image/color"
    DESCRIPTION = "Nodo avanzado de corrección de color con clip inteligente por percentiles."

    def color_correct(self, image, brightness=1.0, contrast=1.0, saturation=1.0, hue=0.0, gamma=1.0, clip=0.0):
        if image is None:
            raise ValueError("Input image is None")

        batch_size = image.shape[0]
        corrected_images = []

        for i in range(batch_size):
            img_tensor = image[i].cpu()
            img_np = (img_tensor.numpy() * 255.0).astype(np.uint8)
            pil_image = Image.fromarray(img_np, mode='RGB')

            if brightness != 1.0:
                enhancer = ImageEnhance.Brightness(pil_image)
                pil_image = enhancer.enhance(brightness)

            if contrast != 1.0:
                enhancer = ImageEnhance.Contrast(pil_image)
                pil_image = enhancer.enhance(contrast)

            if saturation != 1.0:
                enhancer = ImageEnhance.Color(pil_image)
                pil_image = enhancer.enhance(saturation)

            if hue != 0.0:
                pil_image = self._shift_hue(pil_image, hue)

            if gamma != 1.0:
                pil_image = self._apply_gamma(pil_image, gamma)

            if clip > 0.0:
                pil_image = self._apply_clip(pil_image, clip)

            result_np = np.array(pil_image).astype(np.float32) / 255.0
            corrected_images.append(torch.from_numpy(result_np))

        result_tensor = torch.stack(corrected_images, dim=0).to(image.device)
        return (result_tensor,)

    def _shift_hue(self, pil_image, hue_shift):
        if pil_image.mode != 'HSV':
            hsv_image = pil_image.convert('HSV')
        else:
            hsv_image = pil_image

        h, s, v = hsv_image.split()
        shift_amount = int(hue_shift * 255)
        h = h.point(lambda x: (x + shift_amount) % 256)
        hsv_image = Image.merge('HSV', (h, s, v))
        return hsv_image.convert('RGB')

    def _apply_gamma(self, pil_image, gamma):
        if gamma <= 0:
            gamma = 0.1
        lut = []
        for i in range(256):
            val = pow(i / 255.0, 1.0 / gamma) * 255.0
            lut.append(int(max(0, min(255, val))))
        if pil_image.mode == 'RGB':
            return pil_image.point(lut * 3)
        else:
            return pil_image.point(lut)

    def _apply_clip(self, pil_image, clip_value):
        if clip_value <= 0:
            return pil_image

        img_np = np.array(pil_image).astype(np.float32)
        low = clip_value * 100
        high = 100 - (clip_value * 100)

        for c in range(3):
            channel = img_np[:, :, c]
            p_low = np.percentile(channel, low)
            p_high = np.percentile(channel, high)
            if p_high > p_low:
                img_np[:, :, c] = np.clip(
                    (channel - p_low) / (p_high - p_low) * 255.0, 
                    0, 255
                )
        return Image.fromarray(img_np.astype(np.uint8), mode='RGB')


NODE_CLASS_MAPPINGS = {
    "ColorCorrect": ColorCorrect,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ColorCorrect": "🎨 Color Correct (ResetLab Advanced)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]