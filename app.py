"""
==============================================================================
YOLO11x Plant Leaf Detector — Headless FastAPI REST API Backend
==============================================================================

Model Source:
    Hugging Face: https://huggingface.co/gokulrsa/plant-leaf-yolo11x-detector
    Checkpoint:   best.pt (56.87M parameters fine-tuned on plant leaves)

API Documentation:
    - Swagger UI: /docs
    - ReDoc:      /redoc
    - OpenAPI:    /openapi.json

REST Endpoints:
    - GET  /                   -> API Overview & Endpoints Directory (JSON)
    - GET  /api/health         -> Immediate HTTP 200 Healthcheck (JSON)
    - GET  /api/model/info     -> Model Architecture & Weights Metadata (JSON)
    - POST /api/predict        -> Real-Time Leaf Object Detection (JSON)
    - POST /api/capture        -> Leaf Detection & ROI Crop Extraction (JSON)
    - GET  /api/captures/recent-> List of Recent Saved Captures (JSON)
==============================================================================
"""

import os
import sys
import io
import time
import json
import base64
import threading
import urllib.request
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

# Prevent Ultralytics auto-install / analytics checks in cloud runtime
os.environ["YOLO_AUTOINSTALL"] = "0"
os.environ["ULTRALYTICS_AUTOINSTALL"] = "0"

import torch
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, Query, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# Define Base Paths
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
CAPTURES_DIR = BASE_DIR / "outputs" / "captures"
RAW_DIR = CAPTURES_DIR / "raw"
ANNOTATED_DIR = CAPTURES_DIR / "annotated"
CROPS_DIR = CAPTURES_DIR / "crops"
METADATA_DIR = CAPTURES_DIR / "metadata"

for d in [CHECKPOINTS_DIR, RAW_DIR, ANNOTATED_DIR, CROPS_DIR, METADATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Configuration from Environment Variables
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "gokulrsa/plant-leaf-yolo11x-detector")
HF_MODEL_FILE = os.environ.get("HF_MODEL_FILE", "best.pt")
CUSTOM_MODEL_PATH = os.environ.get("MODEL_PATH", "")
START_TIME = time.time()


def download_hf_model(repo_id: str, filename: str, destination_path: Path) -> Path:
    """
    Downloads model weights from Hugging Face Hub with progress logging.
    Tries `huggingface_hub` first, with fallback to direct HTTP download.
    """
    if destination_path.exists() and destination_path.stat().st_size > 1000000:
        print(f"[Model Loader] Found existing model weights at: {destination_path} ({destination_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return destination_path

    print(f"[Model Loader] Downloading '{filename}' from Hugging Face repo '{repo_id}'...", flush=True)
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    # Strategy 1: huggingface_hub
    try:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(destination_path.parent)
        )
        print(f"[Model Loader] Successfully downloaded via huggingface_hub: {downloaded}", flush=True)
        return Path(downloaded)
    except Exception as err:
        print(f"[Model Loader] huggingface_hub download attempt note: {err}. Trying direct HTTP stream...", flush=True)

    # Strategy 2: Direct HTTP Stream Download with Progress
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    temp_path = destination_path.with_suffix(".tmp")
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "YOLO11x-Leaf-API/2.0"}
        )
        with urllib.request.urlopen(req) as response, open(temp_path, "wb") as out_file:
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded_bytes = 0
            chunk_size = 1024 * 1024  # 1MB chunks

            print(f"[Model Loader] Downloading from {url} (Total: {total_size / 1e6:.1f} MB)...", flush=True)
            last_print = time.time()

            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded_bytes += len(chunk)

                if time.time() - last_print > 2.0 or downloaded_bytes == total_size:
                    pct = (downloaded_bytes / total_size * 100) if total_size else 0
                    print(f" • Download Progress: {downloaded_bytes / 1e6:.1f} MB / {total_size / 1e6:.1f} MB ({pct:.1f}%)", flush=True)
                    last_print = time.time()

        if temp_path.exists():
            temp_path.replace(destination_path)
            print(f"[Model Loader] Download complete! Saved to {destination_path}", flush=True)
            return destination_path
    except Exception as e:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"Failed to download model weights from Hugging Face: {e}")

    return destination_path


class ModelManager:
    """
    Manages YOLO11x model loading asynchronously without blocking web server startup.
    Provides thread-safe access and warmup.
    """
    def __init__(self):
        self.model: Optional[YOLO] = None
        self.model_path: Optional[Path] = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.param_count = 0
        self.status = "unloaded"  # "unloaded", "loading", "ready", "error"
        self.error_message: Optional[str] = None
        self._lock = threading.Lock()
        self._ready_event = threading.Event()

    def load_model_background(self):
        """Spawns background thread so HTTP server and healthcheck start instantly."""
        thread = threading.Thread(target=self.load_model, daemon=True, name="ModelLoaderThread")
        thread.start()

    def load_model(self):
        """Loads model weights and runs warmup."""
        with self._lock:
            if self.status == "ready" and self.model is not None:
                return
            self.status = "loading"
            print(f"[Model Loader] Starting model initialization in background...", flush=True)

            try:
                candidate_paths = []
                if CUSTOM_MODEL_PATH:
                    candidate_paths.append(Path(CUSTOM_MODEL_PATH))

                candidate_paths.extend([
                    CHECKPOINTS_DIR / HF_MODEL_FILE,
                    BASE_DIR / "checkpoints" / "best.pt",
                    BASE_DIR / "checkpoints" / "yolo11x_leaf.pt",
                    BASE_DIR / "outputs" / "runs" / "yolo11x_leaf_finetune" / "weights" / "best.pt",
                ])

                found_path = None
                for p in candidate_paths:
                    if p.exists() and p.stat().st_size > 1000000:
                        found_path = p
                        break

                if not found_path:
                    # Download from Hugging Face
                    target_path = CHECKPOINTS_DIR / HF_MODEL_FILE
                    found_path = download_hf_model(HF_MODEL_REPO, HF_MODEL_FILE, target_path)

                self.model_path = found_path
                print(f"[Model Loader] Loading YOLO11x weights from: {self.model_path}...", flush=True)
                self.model = YOLO(str(self.model_path))
                self.param_count = sum(p.numel() for p in self.model.model.parameters())

                # CPU thread tuning
                if self.device == "cpu":
                    try:
                        torch.set_num_threads(min(4, os.cpu_count() or 2))
                    except Exception:
                        pass

                # Warmup
                print("[Model Loader] Running warmup inference...", flush=True)
                dummy_tensor = torch.zeros((1, 3, 640, 640), device=self.device)
                with torch.inference_mode():
                    for _ in range(2):
                        _ = self.model.predict(dummy_tensor, verbose=False)

                self.status = "ready"
                self._ready_event.set()
                print(f"[Model Loader] Model ready! ({self.param_count / 1e6:.2f}M params) Device: {self.device} ({self.device_name})\n", flush=True)
            except Exception as e:
                self.status = "error"
                self.error_message = str(e)
                print(f"[Model Loader] ERROR loading model: {e}", flush=True)

    def ensure_ready(self, timeout: float = 120.0):
        """Ensures model is initialized before running inference."""
        if self.status == "ready" and self.model is not None:
            return
        if self.status == "unloaded":
            self.load_model_background()

        # Wait for background thread to complete
        is_ready = self._ready_event.wait(timeout=timeout)
        if not is_ready or self.model is None:
            if self.error_message:
                raise RuntimeError(f"Model initialization failed: {self.error_message}")
            raise TimeoutError("Model is still downloading/loading from Hugging Face. Please retry shortly.")

    def predict_image(self, img_pil: Image.Image, conf: float = 0.35, imgsz: int = 640) -> Dict[str, Any]:
        """Runs fast inference on a PIL image frame."""
        self.ensure_ready(timeout=60.0)

        W, H = img_pil.size
        t0 = time.perf_counter()

        with torch.inference_mode():
            results = self.model.predict(
                source=img_pil,
                imgsz=imgsz,
                conf=conf,
                device=0 if self.device == "cuda" else "cpu",
                verbose=False
            )[0]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        predictions = []

        if results.boxes is not None and len(results.boxes) > 0:
            boxes_data = results.boxes.data.cpu().numpy()
            for b in boxes_data:
                bx1, by1, bx2, by2, score, cls_id = [float(v) for v in b[:6]]
                predictions.append({
                    "class": "leaf",
                    "class_id": int(cls_id),
                    "confidence": round(score, 4),
                    "box_pixel": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                    "box_norm": [
                        round(bx1 / W, 5),
                        round(by1 / H, 5),
                        round(bx2 / W, 5),
                        round(by2 / H, 5)
                    ]
                })

        return {
            "success": True,
            "latency_ms": round(latency_ms, 1),
            "fps": round(1000.0 / max(1.0, latency_ms), 1),
            "leaf_count": len(predictions),
            "predictions": predictions,
            "image_dims": {"width": W, "height": H}
        }

    def process_and_save_capture(
        self,
        img_pil: Image.Image,
        conf: float = 0.35,
        imgsz: int = 640,
        save_crops: bool = True,
        crop_padding: float = 0.08
    ) -> Dict[str, Any]:
        """
        Executes full-resolution capture workflow:
        - Saves raw full-res photo
        - Runs YOLO11x leaf localization
        - Crops isolated leaf ROI patches (Stage 1 output for disease diagnosis)
        - Saves annotated image with bounding boxes
        - Saves JSON audit log
        - Returns base64 thumbnail of primary crop
        """
        self.ensure_ready(timeout=60.0)

        timestamp_str = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        capture_id = f"capture_{timestamp_str}"

        W, H = img_pil.size
        t0 = time.perf_counter()

        # 1. Save Raw Full-Res Image
        raw_filename = f"{capture_id}_raw.jpg"
        raw_path = RAW_DIR / raw_filename
        img_pil.save(raw_path, format="JPEG", quality=95)

        # 2. Run Inference
        with torch.inference_mode():
            results = self.model.predict(
                source=img_pil,
                imgsz=imgsz,
                conf=conf,
                device=0 if self.device == "cuda" else "cpu",
                verbose=False
            )[0]

        latency_ms = (time.perf_counter() - t0) * 1000.0

        predictions = []
        crop_files = []
        primary_crop_b64 = ""
        crops_data = []

        annotated_img = img_pil.copy()
        draw = ImageDraw.Draw(annotated_img)

        if results.boxes is not None and len(results.boxes) > 0:
            boxes_data = results.boxes.data.cpu().numpy()
            boxes_data = sorted(boxes_data, key=lambda x: float(x[4]), reverse=True)

            for i, b in enumerate(boxes_data):
                bx1, by1, bx2, by2, score, cls_id = [float(v) for v in b[:6]]

                pred_item = {
                    "index": i + 1,
                    "class": "leaf",
                    "class_id": int(cls_id),
                    "confidence": round(score, 4),
                    "box_pixel": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                    "box_norm": [
                        round(bx1 / W, 5),
                        round(by1 / H, 5),
                        round(bx2 / W, 5),
                        round(by2 / H, 5)
                    ]
                }
                predictions.append(pred_item)

                if save_crops:
                    # 3. Extract High-Res Cropped Leaf ROI
                    bw = bx2 - bx1
                    bh = by2 - by1
                    pad_x = bw * crop_padding
                    pad_y = bh * crop_padding

                    crop_x1 = max(0, int(bx1 - pad_x))
                    crop_y1 = max(0, int(by1 - pad_y))
                    crop_x2 = min(W, int(bx2 + pad_x))
                    crop_y2 = min(H, int(by2 + pad_y))

                    crop_pil = img_pil.crop((crop_x1, crop_y1, crop_x2, crop_y2))
                    crop_filename = f"{capture_id}_leaf_{i+1:02d}.jpg"
                    crop_path = CROPS_DIR / crop_filename
                    crop_pil.save(crop_path, format="JPEG", quality=95)
                    crop_files.append(str(crop_path.relative_to(BASE_DIR)).replace("\\", "/"))

                    if i == 0:
                        buffered = io.BytesIO()
                        crop_pil.save(buffered, format="JPEG", quality=85)
                        primary_crop_b64 = "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode("utf-8")

                    crops_data.append({
                        "crop_index": i + 1,
                        "confidence": round(score, 4),
                        "crop_file": crop_filename,
                        "crop_path": str(crop_path.relative_to(BASE_DIR)).replace("\\", "/"),
                        "crop_dimensions": [crop_pil.width, crop_pil.height]
                    })

                # 4. Draw bounding box
                color = "#00ff88" if score >= 0.55 else "#00e5ff"
                draw.rectangle([bx1, by1, bx2, by2], outline=color, width=max(3, int(W / 300)))
                tag_text = f"Leaf {int(score * 100)}%"
                tag_y = max(0, by1 - 22)
                draw.rectangle([bx1, tag_y, bx1 + 95, tag_y + 20], fill="black")
                draw.text((bx1 + 4, tag_y + 2), tag_text, fill=color)

        # 5. Save Annotated Image
        annotated_filename = f"{capture_id}_annotated.jpg"
        annotated_path = ANNOTATED_DIR / annotated_filename
        annotated_img.save(annotated_path, format="JPEG", quality=92)

        # 6. Save Metadata JSON
        metadata = {
            "capture_id": capture_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "leaf_count": len(predictions),
            "latency_ms": round(latency_ms, 1),
            "image_dimensions": {"width": W, "height": H},
            "saved_files": {
                "raw": str(raw_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "annotated": str(annotated_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "crops": crop_files
            },
            "predictions": predictions,
            "crops_summary": crops_data
        }
        meta_path = METADATA_DIR / f"{capture_id}.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        print(f"[CAPTURE SAVED] ID: {capture_id} | Detected: {len(predictions)} leaves | Latency: {latency_ms:.1f}ms", flush=True)

        return {
            "success": True,
            "capture_id": capture_id,
            "leaf_count": len(predictions),
            "latency_ms": round(latency_ms, 1),
            "image_dims": {"width": W, "height": H},
            "predictions": predictions,
            "saved_files": metadata["saved_files"],
            "primary_crop_base64": primary_crop_b64,
            "message": f"Successfully processed {len(predictions)} leaves & cropped ROIs."
        }


# Global model manager instance
model_mgr = ModelManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initializes model in background thread on server startup.
    Allows Uvicorn to bind to 0.0.0.0:$PORT immediately (<0.2s) so healthcheck passes instantly.
    """
    port = os.environ.get("PORT", "8000")
    print("==================================================================", flush=True)
    print("🌿 Starting YOLO11x Plant Leaf Detector REST API...", flush=True)
    print(f" • Host: 0.0.0.0 | Port: {port}", flush=True)
    print(f" • Hugging Face Source: {HF_MODEL_REPO}/{HF_MODEL_FILE}", flush=True)
    print(f" • Swagger UI Docs: http://0.0.0.0:{port}/docs", flush=True)
    print("==================================================================", flush=True)
    model_mgr.load_model_background()
    yield
    print("Shutting down YOLO11x REST API...", flush=True)


# Initialize FastAPI REST API App
app = FastAPI(
    title="YOLO11x Plant Leaf Detector REST API",
    description="High-performance FastAPI REST backend for real-time leaf object detection and Stage 1 crop ROI extraction powered by fine-tuned YOLO11x.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# Enable CORS for cross-origin client integration (Mobile / React / Flutter / Web)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def api_root():
    """
    API Root Directory: Returns API status, documentation links, and available endpoints.
    """
    return {
        "service": "YOLO11x Plant Leaf Detection REST API",
        "status": "online",
        "model_status": model_mgr.status,
        "docs": {
            "swagger_ui": "/docs",
            "redoc": "/redoc",
            "openapi_json": "/openapi.json"
        },
        "endpoints": {
            "GET /api/health": "Health check & runtime metrics",
            "GET /api/model/info": "Model architecture & weights metadata",
            "POST /api/predict": "Real-time leaf detection on uploaded image",
            "POST /api/capture": "Leaf localization & high-res crop extraction",
            "GET /api/captures/recent": "List recent capture metadata logs"
        }
    }


@app.get("/api/health")
async def health_check():
    """
    Immediate HTTP 200 healthcheck endpoint for Railway / Cloud monitoring.
    Never blocks on model download or disk I/O, ensuring healthchecks pass instantly.
    """
    uptime_sec = round(time.time() - START_TIME, 1)
    return {
        "status": "healthy",
        "service": "YOLO11x Plant Leaf Detector",
        "model_status": model_mgr.status,
        "huggingface_repo": HF_MODEL_REPO,
        "model_file": HF_MODEL_FILE,
        "parameters_million": round(model_mgr.param_count / 1e6, 2) if model_mgr.param_count else 56.87,
        "device": model_mgr.device_name,
        "cuda_available": torch.cuda.is_available(),
        "uptime_seconds": uptime_sec,
        "total_captures_saved": len(list(RAW_DIR.glob("*.jpg")))
    }


@app.get("/api/model/info")
async def model_info():
    """Returns detailed information about the model architecture, target class, and weights source."""
    return {
        "architecture": "YOLO11x Object Detection",
        "target_class": "leaf (index 0)",
        "source": f"https://huggingface.co/{HF_MODEL_REPO}",
        "checkpoint_file": HF_MODEL_FILE,
        "status": model_mgr.status,
        "parameters": model_mgr.param_count,
        "weights_path": str(model_mgr.model_path),
        "pipeline_stage": "Stage 1 (Leaf Localization & High-Res Crop Extraction)",
        "downstream_task": "Stage 2 Plant Pathology / Disease Classification"
    }


@app.post("/api/predict")
async def predict_frame(
    file: UploadFile = File(..., description="Image file (JPEG/PNG) to analyze"),
    conf: float = Form(0.35, description="Confidence threshold (0.0 to 1.0)"),
    imgsz: int = Form(640, description="Inference image resolution")
):
    """
    Real-time leaf detection endpoint.
    Accepts an image file and returns bounding box coordinates, confidence scores, and latency.
    """
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        result = model_mgr.predict_image(image, conf=conf, imgsz=imgsz)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.post("/api/capture")
async def capture_photo(
    file: UploadFile = File(..., description="High-resolution image file to process and crop"),
    conf: float = Form(0.35, description="Confidence threshold (0.0 to 1.0)"),
    imgsz: int = Form(640, description="Inference image resolution"),
    save_crops: bool = Form(True, description="Whether to extract and save individual leaf ROI crops")
):
    """
    High-resolution Leaf Photo Capture & Crop Extraction endpoint:
    Processes the image -> Runs YOLO11x -> Crops individual leaf ROI patches ->
    Saves raw + annotated + crops + JSON metadata -> Returns result with base64 preview.
    """
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        result = model_mgr.process_and_save_capture(
            img_pil=image,
            conf=conf,
            imgsz=imgsz,
            save_crops=save_crops
        )
        return JSONResponse(result)
    except Exception as e:
        print(f"[Capture Error] {e}", flush=True)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.get("/api/captures/recent")
async def get_recent_captures(limit: int = Query(10, ge=1, le=50, description="Maximum number of records to return")):
    """Returns list of recent captures saved on the server."""
    try:
        meta_files = sorted(METADATA_DIR.glob("*.json"), key=os.path.getmtime, reverse=True)[:limit]
        captures = []
        for mf in meta_files:
            try:
                captures.append(json.loads(mf.read_text(encoding="utf-8")))
            except Exception:
                continue
        return JSONResponse({"success": True, "count": len(captures), "captures": captures})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


def main():
    """
    Production entrypoint for Railway and Docker.
    Reads $PORT dynamically from environment and binds to 0.0.0.0.
    """
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"Starting YOLO11x REST API on http://{host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
