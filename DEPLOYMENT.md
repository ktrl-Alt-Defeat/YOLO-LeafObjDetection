# 🚀 Railway Deployment Guide — YOLO11x Plant Leaf Detector

This document provides a complete, step-by-step walkthrough for deploying your **YOLO11x Plant Leaf Detector & Real-Time Mobile Scanner** to [Railway](https://railway.com) (or [railway.app](https://railway.app)).

The backend automatically downloads and caches the model weights (`best.pt`, 56.87M parameters) directly from your Hugging Face model repository:
👉 **Hugging Face Model:** [https://huggingface.co/gokulrsa/plant-leaf-yolo11x-detector](https://huggingface.co/gokulrsa/plant-leaf-yolo11x-detector)

---

## 🏗️ Architecture & How It Works

```
                                  ┌───────────────────────────────────────────┐
                                  │      Hugging Face Model Repository        │
                                  │  gokulrsa/plant-leaf-yolo11x-detector     │
                                  │                (best.pt)                  │
                                  └─────────────────────┬─────────────────────┘
                                                        │ Auto-download on startup
                                                        ▼
┌───────────────────────┐   HTTPS (/api/predict)   ┌───────────────────────────────────────────┐
│     Mobile Phone      │ ───────────────────────► │               Railway Host                │
│  (iOS Safari / Chrome)│ ◄─────────────────────── │        (FastAPI + YOLO11x PyTorch)        │
│   Rear Camera Stream  │   Bounding Boxes & Crops │   https://your-service.up.railway.app     │
└───────────────────────┘                          └───────────────────────────────────────────┘
```

1. **Automatic SSL / HTTPS**: Railway automatically generates an SSL certificate (`https://*.up.railway.app`), allowing mobile browsers (Safari on iOS, Chrome on Android) to access the rear camera feed securely.
2. **Zero Large Files in Git**: You don't need to commit the 109MB model weight file to GitHub. On container boot, FastAPI automatically streams and caches `best.pt` directly from Hugging Face into `weights/best.pt`.
3. **Nixpacks / Headless OpenCV**: `nixpacks.toml` automatically installs Linux vision libraries (`libGL`, `glib`, `ffmpeg`) so image processing runs seamlessly in the cloud.

---

## 🛠️ Step 1: Commit and Push Code to GitHub

Open your terminal in `c:\cts\yolo11n` and run:

```bash
# 1. Stage all deployment files
git add .

# 2. Commit the changes
git commit -m "Configure YOLO11x plant leaf detector for Railway deployment"

# 3. Push to your GitHub repository
git push origin main
```

---

## 🚂 Step 2: Create a Project on Railway

1. Go to [railway.com](https://railway.com) (or [railway.app](https://railway.app)) and sign in with your GitHub account.
2. Click **+ New Project** in your dashboard.
3. Select **Deploy from GitHub repo**.
4. Choose your repository from the list (e.g. `yolo11n` or `YOLO-LeafObjDetection`).
5. Click **Deploy Now**.

Railway will automatically detect `railway.json`, `nixpacks.toml`, and `requirements.txt`, install dependencies, and build your container.

---

## ⚙️ Step 3: Set Environment Variables (Recommended)

In your Railway project dashboard:
1. Click on your deployed service card.
2. Go to the **Variables** tab.
3. Click **+ New Variable** and add the following variables:

| Variable Name | Value | Purpose |
|---|---|---|
| `HF_MODEL_REPO` | `gokulrsa/plant-leaf-yolo11x-detector` | Identifies your Hugging Face model repository |
| `HF_MODEL_FILE` | `best.pt` | Specifies the weights checkpoint filename |
| `YOLO_AUTOINSTALL` | `0` | Disables background package auto-updates |
| `ULTRALYTICS_AUTOINSTALL` | `0` | Disables background telemetry checks |

---

## 🌐 Step 4: Generate Your Public HTTPS Domain

To access the scanner from your mobile phone or browser, generate a public URL:

1. Click on your service in Railway.
2. Go to the **Settings** tab.
3. Scroll down to **Networking** ➔ **Public Networking**.
4. Click **Generate Domain**.
5. Railway will give you a public URL like:
   `https://plant-leaf-detector-production.up.railway.app`

---

## 📱 Step 5: Open on Smartphone (Live Camera Scanner)

1. Open your generated Railway URL on your phone's browser (**Safari** on iOS or **Chrome** on Android).
2. Tap **START LIVE SCANNER** and grant camera permissions when prompted.
3. Point your camera at plant leaves:
   - **Auto-Capture Mode (Default):** Point the reticle at a leaf. Once a high-confidence leaf is locked, it automatically snaps a high-res photo, extracts a tight leaf crop ROI (Stage 1), and displays the thumbnail.
   - **Manual Shutter:** Tap the round shutter button at the bottom to capture on demand.
   - **Native Camera:** Tap **NATIVE** to capture with your phone's native camera sensor.

---

## 🔌 API Endpoints Reference

You can also use this deployment as a backend REST API for other mobile or web apps:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the interactive mobile scanner web application |
| `GET` | `/api/health` | Service health status, parameter count, device info, and Hugging Face source |
| `GET` | `/api/model/info` | Detailed model metadata and Stage 1 pipeline specs |
| `POST` | `/api/predict` | Streaming video frame inference (`multipart/form-data` with `file`, `conf`, `imgsz`) |
| `POST` | `/api/capture` | High-res photo capture with ROI cropping and base64 preview (`file`, `conf`, `auto_capture`) |
| `GET` | `/api/captures/recent` | Returns JSON list of recent captures |
| `GET` | `/captures/{subpath}` | Access saved raw images, annotations, and cropped leaf patches |

---

## 💡 Troubleshooting & Tips

- **Build Time**: The first deployment takes ~1.5–2 minutes while Railway installs PyTorch and downloads the 109MB weights from Hugging Face. Subsequent rebuilds are cached and faster.
- **Monitoring Logs**: Click the **Deployments** tab ➔ **View Logs** in Railway to see real-time startup and inference logs.
- **Memory (RAM)**: YOLO11x uses ~250–350 MB RAM in single-worker mode, well within Railway's standard container limits.
- **Persistent Storage (Optional)**: If you want to persist saved captures across deployments, you can attach a Railway Volume at `/app/outputs/captures` under **Settings** ➔ **Volumes**.
