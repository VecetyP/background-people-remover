import argparse
import os
import sys
import cv2
from detector import PersonDetector
from inpainter import ImageInpainter
from interactive import annotate_preview, prompt_user_selection

def main():
    parser = argparse.ArgumentParser(description="Local Background People Remover using YOLO AI & Inpainting")
    parser.add_argument("--input", "-i", type=str, default="assets/test.jpg", help="Path to input photo")
    parser.add_argument("--output", "-o", type=str, default="assets/output.jpg", help="Path to save output photo")
    parser.add_argument("--model", "-m", type=str, default="yolo11m-seg.pt", help="YOLO model path or name (e.g., yolo11m-seg.pt, yolo11x-seg.pt)")
    parser.add_argument("--conf", type=float, default=0.22, help="Detection confidence threshold (default 0.22)")
    parser.add_argument("--remove-ids", type=str, default=None, help="Comma-separated IDs to remove non-interactively (or 'all')")
    parser.add_argument("--auto-bg", action="store_true", help="Automatically remove background people (smaller than 40%% area of main subject)")
    
    args = parser.parse_args()

    # Check input file existence
    if not os.path.exists(args.input):
        print(f"[❌ ERROR] Input file not found: {args.input}")
        print("Please provide a valid image file using --input assets/your_image.jpg")
        sys.exit(1)

    print(f"\n📸 Loading image: {args.input}")
    image = cv2.imread(args.input)
    if image is None:
        print(f"[❌ ERROR] Could not decode image file: {args.input}")
        sys.exit(1)

    # Step 1: Detect People with YOLO AI Model
    print(f"🤖 Running YOLO Person Detector ({args.model})...")
    detector = PersonDetector(model_name=args.model)
    people = detector.detect_people(args.input, conf_threshold=args.conf)

    if not people:
        print("ℹ️ No people detected in the input image. Output will be identical to input.")
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        cv2.imwrite(args.output, image)
        print(f"✅ Output saved to: {args.output}")
        return

    # Step 2: Annotate Preview Image
    preview_path = "assets/preview_detected.jpg"
    annotate_preview(image, people, save_path=preview_path)

    # Step 3: Determine which people to remove
    to_remove = []

    if args.remove_ids:
        # Non-interactive CLI flag provided
        if args.remove_ids.lower() == "all":
            to_remove = people
        else:
            ids_set = set(int(x.strip()) for x in args.remove_ids.split(",") if x.strip().isdigit())
            to_remove = [p for p in people if p["id"] in ids_set]
    elif args.auto_bg:
        # Automatic size heuristic: find largest area person as main subject
        areas = [(p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]) for p in people]
        max_area = max(areas)
        to_remove = [p for p, area in zip(people, areas) if area < 0.4 * max_area]
        print(f"🤖 Auto-selected {len(to_remove)} background people (< 40% main subject area)")
    else:
        # Interactive user prompt
        to_remove = prompt_user_selection(people, preview_path)

    if not to_remove:
        print("ℹ️ No people selected for removal. Exiting without altering image.")
        return

    # Step 4: Generate Mask & Inpaint Background
    print(f"\n🎨 Inpainting {len(to_remove)} person region(s) with local AI gap-filler...")
    inpainter = ImageInpainter(dilation_pixels=12)
    mask = inpainter.create_mask(image.shape, to_remove)
    
    # Save mask preview for verification
    mask_path = "assets/mask_debug.jpg"
    cv2.imwrite(mask_path, mask)
    print(f"  • Mask preview saved to: {mask_path}")

    # Perform inpainting
    result = inpainter.inpaint(image, mask, method="telea", inpaint_radius=7)

    # Step 5: Save Output
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    cv2.imwrite(args.output, result)
    print(f"\n✨ Success! Inpainted photo saved to: {args.output}")

if __name__ == "__main__":
    main()
