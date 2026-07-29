import cv2
import numpy as np
from PIL import Image

class ImageInpainter:
    def __init__(self, dilation_pixels: int = 15, use_lama: bool = True):
        """
        AI Inpainter using LaMa (Large Mask Inpainting) with Fast Fourier Convolutions.
        Reconstructs complex textures, patterns, and background structures cleanly.
        """
        self.dilation_pixels = dilation_pixels
        self.use_lama = use_lama
        self.lama_model = None

        if self.use_lama:
            try:
                from simple_lama_inpainting import SimpleLama
                self.lama_model = SimpleLama()
                print("✨ Loaded LaMa Neural Inpainting Engine")
            except Exception as e:
                print(f"⚠️ LaMa engine warning: {e}. Falling back to OpenCV inpainting.")

    def create_mask(self, image_shape: tuple, target_people: list) -> np.ndarray:
        """
        Generates a 1-channel uint8 binary mask (255 for areas to remove, 0 elsewhere).
        Uses polygon segmentation masks when available, falling back to bounding boxes.
        """
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        for person in target_people:
            if person.get("mask") is not None:
                seg_mask = person["mask"]
                if seg_mask.shape[:2] != (h, w):
                    seg_mask = cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                mask[seg_mask > 0.5] = 255
            else:
                x1, y1, x2, y2 = person["box"]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

        # Dilate mask to cover body outlines, hair edges, and shadows
        if self.dilation_pixels > 0:
            kernel_size = self.dilation_pixels * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray, method: str = "lama") -> np.ndarray:
        """
        Inpaints masked regions.
        :param image_bgr: Input BGR image numpy array
        :param mask: 1-channel binary mask uint8 (255 = inpaint region)
        """
        if method.lower() == "lama" and self.lama_model is not None:
            try:
                # Convert BGR to PIL RGB
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(image_rgb)
                pil_mask = Image.fromarray(mask).convert("L")

                # Perform Neural LaMa Inpainting
                result_pil = self.lama_model(pil_img, pil_mask)

                # Convert back to BGR
                result_rgb = np.array(result_pil)
                return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"⚠️ LaMa inpainting error: {e}. Falling back to OpenCV Telea.")

        # OpenCV Fallback (Telea)
        flag = cv2.INPAINT_NS if method.lower() == "ns" else cv2.INPAINT_TELEA
        inpainted = cv2.inpaint(image_bgr, mask, 7, flag)
        
        blurred_mask = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (15, 15), 0)
        blurred_mask = np.clip(blurred_mask[..., np.newaxis], 0, 1)

        return (inpainted * blurred_mask + image_bgr * (1.0 - blurred_mask)).astype(np.uint8)
