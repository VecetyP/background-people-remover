import cv2
import numpy as np
import os

def annotate_preview(image: np.ndarray, people: list, save_path: str = "assets/preview_detected.jpg") -> str:
    """
    Draws numbered bounding boxes and tags on the image for user selection preview.
    Saves the image to `save_path` and returns the file path.
    """
    preview = image.copy()
    
    # Palette of distinct colors for bounding boxes
    colors = [
        (0, 255, 0),    # Green
        (0, 165, 255),  # Orange
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (255, 100, 0),  # Blue-ish
        (0, 200, 100),  # Mint
        (180, 0, 255),  # Purple
    ]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for person in people:
        p_id = person["id"]
        x1, y1, x2, y2 = person["box"]
        conf = person["conf"]
        color = colors[(p_id - 1) % len(colors)]

        # Draw bounding box
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 3)

        # Prepare ID badge label
        label = f"ID [{p_id}] ({int(conf * 100)}%)"
        
        # Calculate label text background
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        label_bg_y1 = max(0, y1 - text_h - 10)
        label_bg_y2 = y1

        # Draw filled background for label readability
        cv2.rectangle(preview, (x1, label_bg_y1), (x1 + text_w + 10, label_bg_y2), color, -1)
        cv2.putText(preview, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    cv2.imwrite(save_path, preview)
    return save_path

def prompt_user_selection(people: list, preview_path: str) -> list:
    """
    Prints detected people information and prompts user via CLI to choose IDs to remove.
    """
    if not people:
        print("\n[!] No people detected in the image.")
        return []

    print("\n" + "=" * 55)
    print(" 🔍 PERSON DETECTION RESULTS")
    print("=" * 55)
    print(f"Annotated preview image saved to: {preview_path}\n")
    
    for p in people:
        x1, y1, x2, y2 = p["box"]
        w, h = x2 - x1, y2 - y1
        print(f"  • ID [{p['id']}]: Confidence {p['conf']:.2f} | Bounding Box ({w}x{h} px at x={x1}, y={y1})")

    print("\n" + "-" * 55)
    print("Enter the ID(s) of people you want to REMOVE.")
    print("Options:")
    print("  - Comma-separated IDs: e.g. 2, 3, 5")
    print("  - Type 'all' to remove all detected people")
    print("  - Type 'none' or press Enter to keep everyone (cancel)")
    print("-" * 55)

    user_input = input("\nIDs to remove > ").strip().lower()

    if not user_input or user_input == "none":
        print("[+] Keeping all people. No changes made.")
        return []

    if user_input == "all":
        print(f"[+] Selected ALL {len(people)} people for removal.")
        return people

    # Parse list of integers
    selected_ids = set()
    for item in user_input.replace(",", " ").split():
        if item.isdigit():
            selected_ids.add(int(item))

    to_remove = [p for p in people if p["id"] in selected_ids]
    removed_ids_str = ", ".join(str(p["id"]) for p in to_remove)
    print(f"[+] Selected IDs for removal: [{removed_ids_str}]")
    return to_remove
