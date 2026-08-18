# 🚀 Railway Deployment Guide — YOLO11x Plant Leaf Detector REST API

This document provides a complete, step-by-step walkthrough for deploying the **YOLO11x Plant Leaf Detector Headless FastAPI REST API** to [Railway](https://railway.com) (or [railway.app](https://railway.app)).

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
│     Client / App      │ ───────────────────────► │               Railway Host                │
│ (React/Flutter/Python)│ ◄─────────────────────── │        (Headless FastAPI + YOLO11x)       │
│   Image / Camera Byte │   Bounding Boxes & Crops │   https://your-service.up.railway.app     │
└───────────────────────┘                          └───────────────────────────────────────────┘
```

1. **Headless REST API**: Zero frontend dependencies. Pure, lightning-fast JSON endpoints with auto-generated interactive **Swagger UI (`/docs`)** and **ReDoc (`/redoc`)**.
2. **Zero Large Files in Git**: You don't need to commit the 109MB model weight file to GitHub. On container boot, FastAPI automatically streams and caches `best.pt` directly from Hugging Face into `checkpoints/best.pt`.
3. **Instant Healthchecks**: The server starts listening on `0.0.0.0:$PORT` in milliseconds, returning immediate HTTP 200 on `/api/health`.

---

## 🛠️ Step 1: Commit and Push Code to GitHub

Open your terminal in `c:\cts\yolo11n` and run:

```bash
# 1. Stage all deployment files
git add .

# 2. Commit the changes
git commit -m "Deploy pure YOLO11x headless FastAPI REST API on Railway"

# 3. Push to your GitHub repository
git push origin main
```

---

## 🚂 Step 2: Create a Project on Railway

1. Go to [railway.com](https://railway.com) (or [railway.app](https://railway.app)) and sign in with your GitHub account.
2. Click **+ New Project** in your dashboard.
3. Select **Deploy from GitHub repo**.
4. Choose your repository from the list.
5. Click **Deploy Now**.

Railway will automatically detect `railway.json`, `nixpacks.toml`, and `requirements.txt`, install dependencies, and build your container.

---

## ⚙️ Step 3: Set Environment Variables (Optional / Recommended)

In your Railway project dashboard:
1. Click on your deployed service card.
2. Go to the **Variables** tab.
3. Click **+ New Variable** and add:

| Variable Name | Value | Purpose |
|---|---|---|
| `HF_MODEL_REPO` | `gokulrsa/plant-leaf-yolo11x-detector` | Identifies your Hugging Face model repository |
| `HF_MODEL_FILE` | `best.pt` | Specifies the weights checkpoint filename |
| `YOLO_AUTOINSTALL` | `0` | Disables background package auto-updates |
| `ULTRALYTICS_AUTOINSTALL` | `0` | Disables background telemetry checks |

---

## 🌐 Step 4: Generate Your Public HTTPS Domain

1. Click on your service in Railway.
2. Go to the **Settings** tab.
3. Scroll down to **Networking** ➔ **Public Networking**.
4. Click **Generate Domain**.
5. Railway will give you a public URL like:
   `https://plant-leaf-detector-production.up.railway.app`

---

## 🔌 API Endpoints Reference

Once deployed, visit `https://your-service.up.railway.app/docs` to test all endpoints interactively in your browser via Swagger UI!

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API root directory & status overview (JSON) |
| `GET` | `/docs` | Interactive Swagger UI API playground |
| `GET` | `/redoc` | ReDoc API documentation |
| `GET` | `/api/health` | Immediate HTTP 200 healthcheck & runtime metrics |
| `GET` | `/api/model/info` | YOLO11x model parameters and architecture details |
| `POST` | `/api/predict` | Real-time leaf detection on uploaded image (`file`, `conf`, `imgsz`) |
| `POST` | `/api/capture` | Leaf localization & high-res crop extraction (`file`, `conf`, `save_crops`) |
| `GET` | `/api/captures/recent` | History of recent captures and cropped leaves |

---

### Example: Calling `/api/predict` using cURL / Python

#### Using cURL:
```bash
curl -X POST "https://your-service.up.railway.app/api/predict" \
     -F "file=@plant_image.jpg" \
     -F "conf=0.35"
```

#### Using Python `requests`:
```python
import requests

url = "https://your-service.up.railway.app/api/predict"
with open("plant_image.jpg", "rb") as f:
    response = requests.post(url, files={"file": f}, data={"conf": "0.35"})

print(response.json())
```

#### Example JSON Response:
```json
{
  "success": true,
  "latency_ms": 75.2,
  "fps": 13.3,
  "leaf_count": 3,
  "predictions": [
    {
      "class": "leaf",
      "class_id": 0,
      "confidence": 0.885,
      "box_pixel": [124.5, 88.0, 430.2, 512.4],
      "box_norm": [0.1945, 0.1375, 0.6722, 0.8006]
    }
  ],
  "image_dims": {
    "width": 640,
    "height": 640
  }
}
```
