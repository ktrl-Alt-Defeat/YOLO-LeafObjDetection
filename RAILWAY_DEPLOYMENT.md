# 🚂 Railway Deployment Guide — YOLO11x Plant Leaf Detector

This guide provides step-by-step instructions for deploying the fine-tuned **YOLO11x Plant Leaf Detector** and its real-time mobile camera web scanner to [Railway](https://railway.com) (or [railway.app](https://railway.app)).

The backend automatically streams and caches the model weights directly from your Hugging Face repository:
👉 **Hugging Face Model:** [https://huggingface.co/gokulrsa/plant-leaf-yolo11x-detector](https://huggingface.co/gokulrsa/plant-leaf-yolo11x-detector)

---

## 🏗️ Architecture on Railway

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

- **Automatic SSL / HTTPS Domain**: Railway automatically provisions a free public domain (`https://<project-name>.up.railway.app`) with managed TLS, giving smartphones (iOS Safari & Android Chrome) permission to open the rear camera (`getUserMedia`) securely.
- **Automated Nixpacks / Docker Build**: Railway uses `nixpacks.toml` (or `Dockerfile`) to install OpenCV system dependencies (`glib`, `libGL`, `ffmpeg`) and Python 3.10 libraries.
- **Dynamic Weight Caching**: On initial boot, FastAPI downloads and caches `best.pt` directly from Hugging Face into `checkpoints/best.pt`.

---

## 🛠️ Step 1: Push Project to GitHub

Commit your changes and push to your GitHub repository:

```bash
git add .
git commit -m "Configure YOLO11x plant leaf detector for Railway deployment"
git push origin main
```

---

## 🚂 Step 2: Deploy on Railway (2-Minute Setup)

1. Go to [railway.com](https://railway.com) and log in with your GitHub account.
2. Click **+ New Project** (or **Deploy from GitHub repo**).
3. Select **Deploy from GitHub repo** and pick your repository (`yolo11n` or your repo name).
4. Railway will automatically detect the configuration files (`railway.json`, `nixpacks.toml`, `requirements.txt`).

### Configure Environment Variables (Optional / Recommended):
In the project dashboard, click on your service ➔ **Variables** ➔ **+ Add Variable**:

| Variable Name | Value | Purpose |
|---|---|---|
| `HF_MODEL_REPO` | `gokulrsa/plant-leaf-yolo11x-detector` | Hugging Face model repository identifier |
| `HF_MODEL_FILE` | `best.pt` | Checkpoint filename |
| `YOLO_AUTOINSTALL` | `0` | Disables redundant pip checks |
| `ULTRALYTICS_AUTOINSTALL` | `0` | Disables background analytics |

### Generate Public Domain:
1. In your Railway service dashboard, click **Settings**.
2. Scroll down to **Networking** ➔ **Public Networking**.
3. Click **Generate Domain**.
4. You will receive a URL like: `https://plant-leaf-detector-production.up.railway.app`.

---

## 📱 Step 3: Open on Smartphone (Live Camera Scanner)

1. Open your generated Railway URL on your smartphone browser (iOS Safari or Android Chrome).
2. Tap **START LIVE SCANNER** and allow camera permissions.
3. Aim your camera at plant leaves:
   - **Auto-Capture Mode (Default):** Point the reticle at a leaf. The system detects high-confidence bounding boxes and automatically snaps and extracts a cropped leaf ROI.
   - **Manual Shutter:** Tap the round shutter button to capture on demand.
   - **Native Camera:** Tap **NATIVE** to take a full-resolution photo with your native phone camera app.

---

## 🔌 API Endpoints Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the interactive mobile scanner web application |
| `GET` | `/api/health` | Service health status, device info, Hugging Face repo metadata |
| `GET` | `/api/model/info` | YOLO11x model parameters and architecture details |
| `POST` | `/api/predict` | Streaming video frame inference (`multipart/form-data`) |
| `POST` | `/api/capture` | High-res photo capture with Stage 1 leaf ROI cropping and base64 preview |
| `GET` | `/api/captures/recent` | History of recent captures and cropped leaves |
| `GET` | `/captures/{subpath}` | Access saved raw images, annotations, and cropped patches |

---

## 💡 Railway Tips & Performance

1. **Build Time**: The first deployment takes ~1.5–2 minutes while Railway compiles PyTorch dependencies and downloads the 109 MB weights from Hugging Face.
2. **Restart Policy**: Configured in `railway.json` with automatic failure restart (`ON_FAILURE`).
3. **RAM Usage**: YOLO11x runs efficiently on Railway's default container resources (~250–350 MB RAM under active inference).
