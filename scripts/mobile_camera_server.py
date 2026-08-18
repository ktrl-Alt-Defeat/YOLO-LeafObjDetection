"""
==============================================================================
MODULE 8A — LOCAL MOBILE CAMERA TEST SERVER: scripts/mobile_camera_server.py
==============================================================================

Purpose:
    Hosts a high-performance local web server (FastAPI + Uvicorn) with SSL/HTTPS
    support that binds to 0.0.0.0:8000 to enable live rear-camera leaf detection
    and high-resolution auto/manual photo capture from mobile devices.

Workflow:
    1. Mobile phone streams live rear camera frames to laptop GPU for real-time
       bounding-box preview and leaf localization.
    2. Auto-Capture: Automatically triggers when a stable, high-confidence leaf
       is detected in the target reticle.
    3. Manual Capture: User taps shutter or takes native photo at any time.
    4. Photo is transmitted to the laptop server, processed by YOLO11x:
       - Saves original full-res photo (outputs/captures/raw/)
       - Saves annotated detection photo (outputs/captures/annotated/)
       - Extracts and saves isolated high-res cropped leaf patches (outputs/captures/crops/)
       - Saves JSON audit metadata (outputs/captures/metadata/)
       - Returns cropped leaf ROI to mobile client for immediate inspection.

Usage:
    python scripts/mobile_camera_server.py
    python scripts/mobile_camera_server.py --port 8000 --conf 0.35
==============================================================================
"""

import os
import sys

# Prevent Ultralytics from running background pip / uv autoupdates
os.environ["YOLO_AUTOINSTALL"] = "0"
os.environ["ULTRALYTICS_AUTOINSTALL"] = "0"

import io
import time
import json
import base64
import socket
import argparse
import datetime
import ipaddress
from pathlib import Path
from typing import Optional, List, Dict, Any

import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Line buffering on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# Directories for persistent captures
WORKSPACE_ROOT = Path("c:/cts/yolo11n")
CAPTURES_DIR = WORKSPACE_ROOT / "outputs" / "captures"
RAW_DIR = CAPTURES_DIR / "raw"
ANNOTATED_DIR = CAPTURES_DIR / "annotated"
CROPS_DIR = CAPTURES_DIR / "crops"
METADATA_DIR = CAPTURES_DIR / "metadata"

for d in [RAW_DIR, ANNOTATED_DIR, CROPS_DIR, METADATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def get_local_lan_ip() -> str:
    """Detects the laptop's primary IP address on the local Wi-Fi / Ethernet LAN."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        return local_ip
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"


def ensure_ssl_certificates(cert_file: Path, key_file: Path, host_ip: str):
    """Generates a self-signed SSL certificate for local LAN testing."""
    if cert_file.exists() and key_file.exists():
        return

    print("Generating local self-signed SSL certificate for secure mobile camera access...", flush=True)
    try:
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.hazmat.primitives import serialization

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name([
            x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "YOLO Local Dev"),
            x509.NameAttribute(NameOID.COMMON_NAME, host_ip),
        ])

        san_list = [
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
        ]
        try:
            san_list.append(x509.IPAddress(ipaddress.IPv4Address(host_ip)))
        except Exception:
            san_list.append(x509.DNSName(host_ip))

        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
            .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName(san_list), critical=False)
            .sign(key, hashes.SHA256())
        )

        cert_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_bytes(key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        ))
        cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        print("Self-signed SSL certificate created.", flush=True)
    except Exception as e:
        print(f"Warning: Could not auto-generate SSL certificate ({e}). Server will run in HTTP mode.", flush=True)


# Global Model Manager
class ModelManager:
    def __init__(self, model_path: str = "checkpoints/best.pt"):
        self.model_path = Path(model_path)
        self.model: Optional[YOLO] = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.param_count = 0

    def load_model(self):
        if not self.model_path.exists():
            candidates = [
                Path("checkpoints/best.pt"),
                Path("checkpoints/yolo11x_leaf.pt"),
                Path("outputs/runs/yolo11x_leaf_finetune/weights/best.pt"),
                Path("outputs/runs/yolo11x_leaf_50epochs_backup/weights/best.pt"),
            ]
            for c in candidates:
                if c.exists() and c.stat().st_size > 1000000:
                    print(f"Notice: Primary model path '{self.model_path}' not found. Using '{c}'.", flush=True)
                    self.model_path = c
                    break

        print(f"Loading YOLO11x model from: {self.model_path}...", flush=True)
        self.model = YOLO(str(self.model_path))
        self.param_count = sum(p.numel() for p in self.model.model.parameters())

        # GPU Warmup
        dummy_tensor = torch.zeros((1, 3, 640, 640), device=self.device)
        for _ in range(3):
            _ = self.model.predict(dummy_tensor, verbose=False)

        print("YOLO11x loaded successfully.", flush=True)
        print(f"Device:  {self.device}", flush=True)
        print(f"GPU:     {self.device_name}", flush=True)
        print(f"Params:  {self.param_count/1e6:.2f}M parameters\n", flush=True)

    def predict_image(self, img_pil: Image.Image, conf: float = 0.35, imgsz: int = 640) -> Dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Model not initialized.")

        W, H = img_pil.size
        t0 = time.perf_counter()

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
            "image_dims": [W, H]
        }

    def process_and_save_capture(
        self,
        img_pil: Image.Image,
        conf: float = 0.35,
        imgsz: int = 640,
        is_auto: bool = False,
        crop_padding: float = 0.08
    ) -> Dict[str, Any]:
        """
        Executes complete capture workflow:
        - Saves original raw photo to laptop disk
        - Runs YOLO11x leaf localization
        - Crops isolated leaf ROI patches (Stage 1 output)
        - Saves annotated image with bounding boxes
        - Saves JSON audit log
        - Encodes primary cropped leaf to base64 for mobile feedback
        """
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        capture_id = f"capture_{timestamp_str}"
        mode_label = "AUTO" if is_auto else "MANUAL"

        W, H = img_pil.size
        t0 = time.perf_counter()

        # 1. Save Raw Full-Res Image
        raw_filename = f"{capture_id}_raw.jpg"
        raw_path = RAW_DIR / raw_filename
        img_pil.save(raw_path, format="JPEG", quality=95)

        # 2. Run Inference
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

        # Annotated image canvas
        annotated_img = img_pil.copy()
        draw = ImageDraw.Draw(annotated_img)

        if results.boxes is not None and len(results.boxes) > 0:
            boxes_data = results.boxes.data.cpu().numpy()
            # Sort by confidence descending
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

                # 3. Extract High-Res Cropped Leaf ROI Patch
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
                crop_files.append(str(crop_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"))

                # Capture preview base64 of the top detected leaf
                if i == 0:
                    buffered = io.BytesIO()
                    crop_pil.save(buffered, format="JPEG", quality=85)
                    primary_crop_b64 = "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode("utf-8")

                crops_data.append({
                    "crop_index": i + 1,
                    "confidence": round(score, 4),
                    "crop_file": crop_filename,
                    "crop_dimensions": [crop_pil.width, crop_pil.height]
                })

                # Draw bounding box on annotated full image
                color = "#00ff88" if score >= 0.55 else "#00e5ff"
                draw.rectangle([bx1, by1, bx2, by2], outline=color, width=4)
                
                tag_text = f"Leaf {int(score * 100)}%"
                tag_y = max(0, by1 - 22)
                draw.rectangle([bx1, tag_y, bx1 + 100, tag_y + 20], fill="rgba(10, 14, 20, 220)")
                draw.text((bx1 + 4, tag_y + 2), tag_text, fill=color)

        # 4. Save Annotated Image
        annotated_filename = f"{capture_id}_annotated.jpg"
        annotated_path = ANNOTATED_DIR / annotated_filename
        annotated_img.save(annotated_path, format="JPEG", quality=92)

        # 5. Save JSON Metadata
        metadata = {
            "capture_id": capture_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "mode": mode_label,
            "leaf_count": len(predictions),
            "latency_ms": round(latency_ms, 1),
            "image_dimensions": {"width": W, "height": H},
            "saved_files": {
                "raw": str(raw_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
                "annotated": str(annotated_path.relative_to(WORKSPACE_ROOT)).replace("\\", "/"),
                "crops": crop_files
            },
            "predictions": predictions,
            "crops_summary": crops_data
        }

        meta_path = METADATA_DIR / f"{capture_id}.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        # Terminal Log Banner on Laptop
        print(f"\n[{mode_label} CAPTURE RECEIVED FROM MOBILE]", flush=True)
        print(f" • Capture ID:  {capture_id}", flush=True)
        print(f" • Raw Saved:   {raw_path.relative_to(WORKSPACE_ROOT)} ({W}x{H})", flush=True)
        print(f" • Detected:    {len(predictions)} leaves (Inference: {latency_ms:.1f}ms)", flush=True)
        if len(predictions) > 0:
            top_conf = predictions[0]['confidence'] * 100
            print(f" • Top Conf:    {top_conf:.1f}%", flush=True)
            print(f" • Crops Saved: {len(crop_files)} leaf ROI patches in outputs/captures/crops/", flush=True)
            print(f" → Ready for Downstream EfficientNetV2 Classification!\n", flush=True)
        else:
            print(f" • Notice:      No leaves detected above threshold conf={conf:.2f}\n", flush=True)

        return {
            "success": True,
            "capture_id": capture_id,
            "mode": mode_label,
            "leaf_count": len(predictions),
            "latency_ms": round(latency_ms, 1),
            "image_dims": [W, H],
            "predictions": predictions,
            "saved_files": metadata["saved_files"],
            "primary_crop_base64": primary_crop_b64,
            "message": f"Successfully captured {len(predictions)} leaves & saved to laptop GPU server!"
        }


# Initialize FastAPI app
app = FastAPI(title="YOLO11x Mobile Leaf Scanner & Auto-Capture Server", version="2.0.0")
model_mgr = ModelManager()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path("web/mobile_scanner")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Mount captures directory for direct browser viewing
if CAPTURES_DIR.exists():
    app.mount("/captures", StaticFiles(directory=str(CAPTURES_DIR)), name="captures")


@app.get("/", response_class=HTMLResponse)
async def serve_scanner_app():
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse("<h2>Mobile scanner interface not found at web/mobile_scanner/index.html</h2>", status_code=404)


@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "model": "YOLO11x Leaf Detector (100 Epochs Fine-Tuned)",
        "parameters_million": round(model_mgr.param_count / 1e6, 2),
        "device": model_mgr.device_name,
        "cuda_available": torch.cuda.is_available(),
        "total_captures_saved": len(list(RAW_DIR.glob("*.jpg")))
    }


@app.post("/api/predict")
async def predict_frame(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    imgsz: int = Form(640)
):
    """Real-time streaming frame inference endpoint."""
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        result = model_mgr.predict_image(image, conf=conf, imgsz=imgsz)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.post("/api/capture")
async def capture_photo(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    imgsz: int = Form(640),
    auto_capture: bool = Form(False)
):
    """
    High-resolution Photo Capture endpoint (Auto & Manual):
    Receives photo from phone -> Saves raw image on laptop -> Runs YOLO11x ->
    Crops leaf ROIs -> Saves annotated + crops + metadata -> Returns result with preview.
    """
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        result = model_mgr.process_and_save_capture(
            img_pil=image,
            conf=conf,
            imgsz=imgsz,
            is_auto=auto_capture
        )
        return JSONResponse(result)
    except Exception as e:
        print(f"Error processing capture: {e}", flush=True)
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.get("/api/captures/recent")
async def get_recent_captures(limit: int = Query(10, ge=1, le=50)):
    """Returns list of recent captures saved on laptop server."""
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


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO11x Mobile Camera & Auto-Capture Local Test Server")
    parser.add_argument("--model", type=str, default="checkpoints/best.pt", help="Path to best.pt (default: checkpoints/best.pt)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default: 0.35)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution for inference (default: 640)")
    parser.add_argument("--ssl", action="store_true", default=True, help="Enable HTTPS with self-signed SSL (default: True for mobile camera support)")
    parser.add_argument("--no-ssl", action="store_false", dest="ssl", help="Disable HTTPS and run in HTTP mode")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Initialize model
    model_mgr.model_path = Path(args.model)
    model_mgr.load_model()

    # 2. Network Discovery & SSL setup
    local_ip = get_local_lan_ip()
    cert_file = Path("web/mobile_scanner/cert.pem")
    key_file = Path("web/mobile_scanner/key.pem")

    use_https = args.ssl
    if use_https:
        ensure_ssl_certificates(cert_file, key_file, local_ip)
        if not (cert_file.exists() and key_file.exists()):
            use_https = False

    protocol = "https" if use_https else "http"

    # 3. Print Clear Server & Mobile Access Banners
    print("\n" + "=" * 75, flush=True)
    print("🌿 YOLO11x REAL-TIME MOBILE CAMERA & AUTO-CAPTURE SERVER", flush=True)
    print("=" * 75, flush=True)
    print(f"Model:   YOLO11x 100-Epoch Fine-Tuned (56.87M params)")
    print(f"Device:  {model_mgr.device} ({model_mgr.device_name})")
    print(f"Storage: {CAPTURES_DIR} (raw, crops, annotated, metadata)")
    print("-" * 75, flush=True)
    print("Server running:", flush=True)
    print(f"{protocol}://0.0.0.0:{args.port}", flush=True)
    print(f"\nLaptop local IP:\n{protocol}://{local_ip}:{args.port}", flush=True)
    print(f"\nMobile URL:\n{protocol}://{local_ip}:{args.port}", flush=True)
    print("-" * 75, flush=True)
    print("Mobile features:", flush=True)
    print("1. [Auto-Capture Mode]: Point at a leaf — captures and crops automatically!", flush=True)
    print("2. [Manual Capture]: Tap shutter or take photo to capture immediately.", flush=True)
    print("3. All raw photos & cropped leaf patches are sent to and saved on this laptop.", flush=True)
    print("-" * 75, flush=True)
    print("Instructions for Mobile Phone:", flush=True)
    print("1. Connect phone and laptop to the same Wi-Fi network.", flush=True)
    print(f"2. Open this link on your phone: {protocol}://{local_ip}:{args.port}", flush=True)
    if use_https:
        print("   (Tap 'Advanced' -> 'Proceed to site' if Chrome warns about self-signed SSL).", flush=True)
    print("3. Allow camera permission and point at plant leaves.", flush=True)
    print("=" * 75, flush=True)
    print("Press Ctrl+C in this terminal to stop the server.\n", flush=True)

    # 4. Start Uvicorn Server
    if use_https:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            ssl_keyfile=str(key_file),
            ssl_certfile=str(cert_file),
            log_level="warning"
        )
    else:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
