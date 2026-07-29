import cv2
import numpy as np
import os

def create_sample_image(output_path="assets/test.jpg"):
    """
    Creates a sample test image containing a scene with multiple people figures.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 800x600 background scene (gradient sky + ground)
    h, w = 600, 800
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky gradient
    for y in range(400):
        r = int(135 + y * (200 - 135) / 400)
        g = int(206 + y * (230 - 206) / 400)
        b = int(235 + y * (255 - 235) / 400)
        img[y, :] = (b, g, r)

    # Ground (grass/park)
    img[400:, :] = (50, 150, 50)

    # Draw Sun
    cv2.circle(img, (700, 100), 50, (0, 255, 255), -1)

    # Save initial landscape
    cv2.imwrite(output_path, img)
    print(f"Sample test background created at {output_path}")

if __name__ == "__main__":
    create_sample_image()
