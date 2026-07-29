## Interactive Web Interface (Drag-and-Drop Photo Upload)

Launch the local Web Studio server:
```bash
.\venv\Scripts\python.exe -m uvicorn src.app:app --host 127.0.0.1 --port 8080
```
Open your browser and go to **`http://127.0.0.1:8080`**.

### Web Studio Features:
- 📸 **Direct Photo Upload**: Drag & drop any photo file directly into the browser.
- 🎯 **Interactive Bounding Box Canvas**: Click on detected person boxes over the photo to toggle removal (highlights red).
- 🤖 **Auto-Select Background**: Automatically flags smaller/background people with one click.
- 🎨 **Inpaint & Download**: Renders clean photo with side-by-side original vs inpainted comparison and instant download.

---

## Quick Start (Command Line)

### 1. Run Interactive Person Removal
Place your image in `assets/test.jpg` (or specify any path) and run:
```bash
.\venv\Scripts\python.exe src/main.py --input assets/test.jpg --output assets/output.jpg
```

### 2. How It Works
1. **YOLO AI Detection**: Uses YOLO (`yolov8n.pt`) to detect people in the image.
2. **Interactive Preview**: Generates `assets/preview_detected.jpg` with numbered bounding boxes (`ID [1]`, `ID [2]`, etc.).
3. **Selection**: Prompts you in the terminal to enter the ID(s) of background people you wish to remove (e.g., `2, 4` or `all`).
4. **Local AI Inpainting**: Generates a masked region around the selected people (with edge expansion) and fills in background gaps seamlessly.
5. **Output**: Saves the processed image to `assets/output.jpg`.

---

## CLI Options

| Flag | Description | Default |
|------|-------------|---------|
| `--input`, `-i` | Path to input photo | `assets/test.jpg` |
| `--output`, `-o` | Path to save output photo | `assets/output.jpg` |
| `--model`, `-m` | YOLO model weights (`yolov8n.pt`, `yolov8s.pt`, etc.) | `yolov8n.pt` |
| `--conf` | Confidence detection threshold | `0.3` |
| `--remove-ids` | Remove specific IDs non-interactively (e.g. `--remove-ids 2,3` or `all`) | `None` |
| `--auto-bg` | Auto-detect & remove smaller background people | `False` |
