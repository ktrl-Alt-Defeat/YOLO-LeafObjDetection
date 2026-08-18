# 🌿 Render Deployment Guide — YOLO11x Plant Leaf Detector

This guide explains how to deploy the fine-tuned **YOLO11x Plant Leaf Detector** and its real-time mobile camera scanner web application to [Render](https://render.com).

The server automatically downloads and caches the model weights directly from your Hugging Face model repository:
👉 **Hugging Face Model:** [https://huggingface.co/gokulrsa/plant-leaf-yolo11x-detector](https://huggingface.co/gokulrsa/plant-leaf-yolo11x-detector)

---

## 🚀 Architecture Overview

```
                                  ┌───────────────────────────────────────────┐
                                  │      Hugging Face Model Repository        │
                                  │  gokulrsa/plant-leaf-yolo11x-detector     │
                                  │                (best.pt)                  │
                                  └─────────────────────┬─────────────────────┘
                                                        │ Auto-download on startup
                                                        ▼
┌───────────────────────┐   HTTPS (/api/predict)   ┌───────────────────────────────────────────┐
│     Mobile Phone      │ ───────────────────────► │             Render Cloud Host             │
│  (iOS Safari / Chrome)│ ◄─────────────────────── │        (FastAPI + YOLO11x PyTorch)        │
│   Rear Camera Stream  │   Bounding Boxes & Crops │   https://your-service.onrender.com       │
└───────────────────────┘                          └───────────────────────────────────────────┘
```

- **Render Managed HTTPS**: Render provides free, automatic SSL certificates (`https://*.onrender.com`), enabling full mobile rear camera access (`getUserMedia`) on iOS Safari and Android Chrome without security warnings.
- **Dynamic Weight Retrieval**: On initial boot, the FastAPI backend checks for `weights/best.pt`. If absent, it automatically streams and caches the 109 MB YOLO11x weights directly from Hugging Face Hub.
- **Stage 1 Leaf Cropping**: The app isolates high-resolution leaf ROIs ready for downstream Stage 2 disease diagnostic pipelines.

---

## 🛠️ Step 1: Push Your Code to GitHub

Ensure all deployment files (`app.py`, `render.yaml`, `Dockerfile`, `requirements.txt`, `web/`) are committed and pushed to your GitHub repository:

```bash
git add .
git commit -m "Configure YOLO11x plant leaf detector for Render deployment with Hugging Face model integration"
git push origin main
```

---

## 🌐 Step 2: Deploy on Render

### Option A: 1-Click Blueprint Deployment (Recommended)

1. Log into your [Render Dashboard](https://dashboard.render.com).
2. Click **New +** (top right) and select **Blueprint**.
3. Connect your GitHub repository.
4. Render will detect `render.yaml` and configure the service automatically:
   - **Service Name:** `plant-leaf-yolo11x-detector`
   - **Runtime:** Python
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1`
   - **Health Check Path:** `/api/health`
5. Click **Apply**. Render will build the environment, download the weights from Hugging Face, and deploy your service!

---

### Option B: Manual Web Service Setup

If you prefer to configure the service manually in the Render UI:

1. In the Render Dashboard, click **New +** -> **Web Service**.
2. Select your repository.
3. Configure the following fields:

| Field | Value |
|---|---|
| **Name** | `plant-leaf-yolo11x-detector` |
| **Region** | Oregon (US West) or closest to your users |
| **Branch** | `main` |
| **Runtime** | `Python` |
| **Build Command** | `pip install --upgrade pip && pip install -r requirements.txt` |
| **Start Command** | `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1` |
| **Instance Type** | `Starter` (recommended) or `Free` |

4. Under **Advanced** -> **Environment Variables**, add:

| Key | Value | Purpose |
|---|---|---|
| `HF_MODEL_REPO` | `gokulrsa/plant-leaf-yolo11x-detector` | Hugging Face model identifier |
| `HF_MODEL_FILE` | `best.pt` | Model checkpoint filename |
| `PYTHON_VERSION` | `3.10.12` | Stable Python runtime |
| `YOLO_AUTOINSTALL` | `0` | Disables redundant pip checks |
| `ULTRALYTICS_AUTOINSTALL` | `0` | Disables background analytics |

5. Set **Health Check Path** to `/api/health`.
6. Click **Create Web Service**.

---

### Option C: Docker Deployment

You can also deploy using the included `Dockerfile`:

1. In Render, select **New +** -> **Web Service**.
2. Select **Docker** as the runtime.
3. Render will automatically build the container from `Dockerfile` and expose port `$PORT`.

---

## 📱 Step 3: Using the Mobile Camera Scanner

Once the build completes, Render will provide a public URL such as:
`https://plant-leaf-yolo11x-detector.onrender.com`

1. Open this URL on your **smartphone** (iOS Safari or Android Chrome).
2. Tap **START LIVE SCANNER** and allow camera permissions.
3. Point your camera at plant leaves:
   - **Auto-Capture Mode (Default):** Point the reticle at a leaf. The system tracks high-confidence detections and automatically captures and extracts a cropped leaf ROI.
   - **Manual Shutter:** Tap the round shutter button to snap and crop on demand.
   - **Native Camera:** Tap **NATIVE** to take a full-resolution photo using your phone's default camera app.

---

## 🔌 API Endpoints Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the interactive mobile leaf scanner web app |
| `GET` | `/api/health` | Returns service health, uptime, device info, and Hugging Face source |
| `GET` | `/api/model/info` | Returns model architecture and fine-tuning metadata |
| `POST` | `/api/predict` | Streaming frame inference (Accepts `multipart/form-data` with `file`, `conf`, `imgsz`) |
| `POST` | `/api/capture` | High-res photo capture with ROI cropping and base64 preview (`file`, `conf`, `auto_capture`) |
| `GET` | `/api/captures/recent` | Lists recent captures saved on the server |
| `GET` | `/captures/{subpath}` | Access saved raw photos, annotated images, and cropped leaf patches |

---

## ⚙️ Optimization & Tips for Render Hosting

### 1. Memory Management (RAM)
- YOLO11x (56.87M parameters) takes ~250–350 MB RAM in FP32 on CPU.
- The `Starter` plan (512 MB – 1 GB RAM) handles real-time single-worker inference smoothly.
- The FastAPI backend uses `torch.inference_mode()` and single worker mode (`--workers 1`) to ensure minimal memory overhead.

### 2. Free Tier Cold Starts
- If deploying on the Render **Free tier**, the container spins down after 15 minutes of inactivity.
- The initial wake-up may take 30–50 seconds to boot and download weights from Hugging Face if cached disk is recycled.
- The `Starter` tier ($7/mo) keeps the instance warm 24/7 with zero cold start delay.

### 3. Testing Locally
To test the exact Render backend locally before pushing:

```bash
# Set port and start
python app.py
```
Open [http://localhost:8000](http://localhost:8000) in your browser.
