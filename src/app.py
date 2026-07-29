import os
import uuid
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from detector import PersonDetector
from inpainter import ImageInpainter

app = FastAPI(title="Background People Remover Web App")

# Directories for uploads and generated outputs
UPLOAD_DIR = os.path.join("assets", "uploads")
OUTPUT_DIR = os.path.join("assets", "outputs")
STATIC_DIR = os.path.join("src", "static")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global detector & inpainter instances
detector = PersonDetector(model_name="yolo11m-seg.pt")
inpainter = ImageInpainter(dilation_pixels=15, use_lama=True)

# In-memory storage for active sessions
sessions = {}

# Serve static frontend files
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/assets", StaticFiles(directory="assets"), name="assets")

class InpaintRequest(BaseModel):
    session_id: str
    remove_ids: List[int]
    dilation: int = 12

@app.get("/")
def read_root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

@app.post("/api/upload")
async def upload_photo(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    session_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    filename = f"{session_id}{ext}"
    filepath = os.path.join(UPLOAD_DIR, filename)

    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)

    image = cv2.imread(filepath)
    if image is None:
        raise HTTPException(status_code=400, detail="Failed to decode uploaded image.")

    h, w = image.shape[:2]

    # Run YOLO Person Detection
    people = detector.detect_people(filepath, conf_threshold=0.25)

    # Heuristic for background tagging: find max area
    if people:
        areas = [(p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]) for p in people]
        max_area = max(areas)
        for p, area in zip(people, areas):
            p["is_bg"] = bool(area < 0.45 * max_area)
    
    # Store session metadata
    sessions[session_id] = {
        "session_id": session_id,
        "filepath": filepath,
        "filename": filename,
        "width": w,
        "height": h,
        "people": people
    }

    # Remove mask objects before sending JSON
    people_json = []
    for p in people:
        people_json.append({
            "id": p["id"],
            "box": p["box"],
            "conf": round(p["conf"], 2),
            "is_bg": p.get("is_bg", False)
        })

    return {
        "session_id": session_id,
        "width": w,
        "height": h,
        "image_url": f"/assets/uploads/{filename}",
        "people": people_json
    }

@app.post("/api/inpaint")
def inpaint_photo(req: InpaintRequest):
    if req.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")

    session = sessions[req.session_id]
    image_path = session["filepath"]
    image = cv2.imread(image_path)

    all_people = session["people"]
    to_remove = [p for p in all_people if p["id"] in req.remove_ids]

    if not to_remove:
        # Nothing removed, return original
        return {
            "output_url": f"/assets/uploads/{session['filename']}",
            "removed_count": 0
        }

    custom_inpainter = ImageInpainter(dilation_pixels=req.dilation, use_lama=True)
    mask = custom_inpainter.create_mask(image.shape, to_remove)
    inpainted = custom_inpainter.inpaint(image, mask, method="lama")

    output_filename = f"inpainted_{req.session_id}.jpg"
    output_filepath = os.path.join(OUTPUT_DIR, output_filename)
    cv2.imwrite(output_filepath, inpainted)

    return {
        "output_url": f"/assets/outputs/{output_filename}",
        "removed_count": len(to_remove)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
