---
project: Background People Remover
status: 💡 Idea
tags: [project, python, image-processing]
started: 2026-07-30
language: Python
---

## What It Is

> A local program designed to detect and remove background people from photographs automatically or interactively.

---

## Goals

- [ ] Set up local environment and project structure
- [ ] Implement person detection and segmentation
- [ ] Implement background inpainting and reconstruction
- [ ] Build user interface/workflow for local execution

---

## Tech Stack

| Layer | Tool / Language |
|-------|----------------|
| Language | Python 3.14 |
| Detection Model | YOLOv8 (Ultralytics) |
| Inpainting Engine | OpenCV Local AI / Fast Marching & Telea |
| Vision / Math | OpenCV, NumPy, PyTorch |
| Platform | Windows / Local Desktop |

---

## Architecture / How It Works

1. `src/detector.py`: YOLO object detection extracts person bounding boxes & confidence scores.
2. `src/interactive.py`: Renders numbered ID preview boxes (`assets/preview_detected.jpg`) & prompts user selection via CLI.
3. `src/inpainter.py`: Generates dilated binary masks & applies inpainting algorithm for smooth background filling.
4. `src/main.py`: Command Line Interface coordinating detection, selection, inpainting, and saving output.

---

## Progress Log

### 2026-07-30
- Initialized project folder structure and GitHub integration files (`.gitignore`, `README.md`, `git init`).
- Configured Python virtual environment (`venv`) and installed AI vision dependencies (`ultralytics`, `torch`, `opencv-python`, `fastapi`, `uvicorn`).
- Implemented modular architecture: `detector.py`, `inpainter.py`, `interactive.py`, `main.py`.
- Built interactive Web UI Studio (`src/app.py`, `index.html`, `style.css`, `app.js`) featuring direct photo drag-and-drop, interactive bounding box canvas selection, and side-by-side result comparison at `http://127.0.0.1:8080`.

### 2026-08-13
- Audited project implementation across CLI, FastAPI backend, YOLOv11 segmentation, and LaMa neural inpainting modules.
- Created structured project roadmap and next steps in [[Projects/Background People Remover/Todo|Todo.md]].

---

## Problems & Solutions

| Problem | Solution / Notes |
|---------|-----------------|
| | |

---

## Ideas & Future Features

- Automatic detection of non-subject background people
- Manual masking/refinement option
- High-resolution inpainting

---

## Links & Resources

- 

---

*Folder: [[Projects/PROJECTS - README]]*
