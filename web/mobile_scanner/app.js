/**
 * ==============================================================================
 * YOLO11x Mobile Leaf Scanner — Client Controller: web/mobile_scanner/app.js
 * ==============================================================================
 * Features:
 *   - Real-time video frame inference with GPU YOLO11x backend.
 *   - Automatic Leaf Capture: Triggered when high-confidence leaf is aligned in reticle.
 *   - Manual Leaf Capture: Tap shutter or native camera at any time.
 *   - Transmits full-res photo to laptop server, saves raw + annotated + cropped ROI patches.
 *   - Real-time Stage 1 Cropped Leaf patch inspection modal.
 */

class MobileLeafScanner {
    constructor() {
        // DOM Elements
        this.video = document.getElementById('camera-video');
        this.photoView = document.getElementById('static-photo-view');
        this.canvas = document.getElementById('detection-canvas');
        this.ctx = this.canvas.getContext('2d');
        this.reticleBox = document.getElementById('reticle-box');
        this.reticleStatusText = document.getElementById('reticle-status-text');
        this.shutterFlash = document.getElementById('shutter-flash');
        this.overlay = document.getElementById('permission-overlay');
        
        // Buttons & Badges
        this.btnStartCamera = document.getElementById('btn-start-camera');
        this.inputFileCamera = document.getElementById('input-file-camera');
        this.btnSwitchCamera = document.getElementById('btn-camera-switch');
        this.btnSettingsToggle = document.getElementById('btn-settings-toggle');
        this.btnCloseSettings = document.getElementById('btn-close-settings');
        this.settingsDrawer = document.getElementById('settings-drawer');
        this.btnFreeze = document.getElementById('btn-freeze');
        this.btnCapture = document.getElementById('btn-capture');
        this.btnAutoToggle = document.getElementById('btn-auto-toggle');
        this.lblAutoMode = document.getElementById('lbl-auto-mode');
        this.statusPill = document.getElementById('server-status-pill');
        this.statusPulse = document.getElementById('status-pulse');
        this.toastEl = document.getElementById('toast');

        // Metrics elements
        this.valLeafCount = document.getElementById('val-leaf-count');
        this.valLatency = document.getElementById('val-latency');
        this.valFps = document.getElementById('val-fps');
        this.valTopConf = document.getElementById('val-top-conf');

        // Capture Result Card Elements
        this.captureCardOverlay = document.getElementById('capture-result-card');
        this.capCropImg = document.getElementById('cap-crop-img');
        this.capModeLabel = document.getElementById('cap-mode-label');
        this.capLeafCount = document.getElementById('cap-leaf-count');
        this.capConfVal = document.getElementById('cap-conf-val');
        this.capLatencyVal = document.getElementById('cap-latency-val');
        this.capSavePath = document.getElementById('cap-save-path');
        this.btnCloseCapCard = document.getElementById('btn-close-cap-card');
        this.btnResumeScan = document.getElementById('btn-resume-scan');

        // Settings inputs
        this.chkAutoCapture = document.getElementById('chk-auto-capture');
        this.sliderAutoConf = document.getElementById('slider-auto-conf');
        this.lblAutoConfVal = document.getElementById('lbl-auto-conf-val');
        this.sliderCooldown = document.getElementById('slider-cooldown');
        this.lblCooldownVal = document.getElementById('lbl-cooldown-val');
        this.sliderConf = document.getElementById('slider-conf');
        this.lblConfVal = document.getElementById('lbl-conf-val');
        this.sliderInterval = document.getElementById('slider-scan-interval');
        this.lblIntervalVal = document.getElementById('lbl-interval-val');
        this.chkShowBoxes = document.getElementById('chk-show-boxes');
        this.chkShowLabels = document.getElementById('chk-show-labels');

        // State variables
        this.stream = null;
        this.currentFacingMode = 'environment';
        this.isScanning = false;
        this.isFrozen = false;
        this.isProcessingFrame = false;
        this.isStaticPhoto = false;
        this.isCapturing = false;

        // Auto-capture parameters
        this.autoCaptureEnabled = true;
        this.autoCaptureConfGate = parseFloat(this.sliderAutoConf.value) || 0.50;
        this.autoCaptureCooldownMs = (parseFloat(this.sliderCooldown.value) || 3.5) * 1000;
        this.lastCaptureTime = 0;
        this.consecutiveHits = 0;
        this.autoDismissTimer = null;

        // Calibration
        this.confThreshold = parseFloat(this.sliderConf.value) || 0.35;
        this.scanIntervalMs = parseInt(this.sliderInterval.value) || 100;
        this.showBoxes = true;
        this.showLabels = true;

        // Latency and FPS tracking
        this.fpsCounter = 0;
        this.fpsLastTime = performance.now();
        this.currentFps = 0;
        this.currentPredictions = [];

        // Offscreen canvas for frame capture
        this.captureCanvas = document.createElement('canvas');
        this.captureCtx = this.captureCanvas.getContext('2d');

        // Audio synthesizer for camera shutter sound
        this.audioCtx = null;

        this.initEvents();
        this.checkServerHealth();
    }

    initEvents() {
        this.btnStartCamera.addEventListener('click', () => this.startCamera());
        this.inputFileCamera.addEventListener('change', (e) => this.handleNativePhoto(e));
        this.btnSwitchCamera.addEventListener('click', () => this.toggleCamera());
        this.btnSettingsToggle.addEventListener('click', () => this.toggleSettings(true));
        this.btnCloseSettings.addEventListener('click', () => this.toggleSettings(false));

        this.btnAutoToggle.addEventListener('click', () => this.toggleAutoCapture());
        this.btnFreeze.addEventListener('click', () => this.toggleFreeze());
        this.btnCapture.addEventListener('click', () => this.triggerCapture(false));

        this.btnCloseCapCard.addEventListener('click', () => this.hideCaptureCard());
        this.btnResumeScan.addEventListener('click', () => this.hideCaptureCard());

        // Settings Listeners
        this.chkAutoCapture.addEventListener('change', (e) => {
            this.setAutoCaptureState(e.target.checked);
        });

        this.sliderAutoConf.addEventListener('input', (e) => {
            this.autoCaptureConfGate = parseFloat(e.target.value);
            this.lblAutoConfVal.textContent = this.autoCaptureConfGate.toFixed(2);
        });

        this.sliderCooldown.addEventListener('input', (e) => {
            const sec = parseFloat(e.target.value);
            this.autoCaptureCooldownMs = sec * 1000;
            this.lblCooldownVal.textContent = `${sec.toFixed(1)} s`;
        });

        this.sliderConf.addEventListener('input', (e) => {
            this.confThreshold = parseFloat(e.target.value);
            this.lblConfVal.textContent = this.confThreshold.toFixed(2);
            if (this.isStaticPhoto) {
                this.renderDetections();
            }
        });

        this.sliderInterval.addEventListener('input', (e) => {
            this.scanIntervalMs = parseInt(e.target.value);
            this.lblIntervalVal.textContent = `${this.scanIntervalMs} ms`;
        });

        this.chkShowBoxes.addEventListener('change', (e) => {
            this.showBoxes = e.target.checked;
            this.renderDetections();
        });

        this.chkShowLabels.addEventListener('change', (e) => {
            this.showLabels = e.target.checked;
            this.renderDetections();
        });

        window.addEventListener('resize', () => this.resizeCanvas());
        this.video.addEventListener('loadedmetadata', () => this.resizeCanvas());
    }

    async checkServerHealth() {
        try {
            const resp = await fetch('/api/health');
            if (resp.ok) {
                const data = await resp.json();
                const dev = data.device ? ` (${data.device})` : '';
                this.statusPill.textContent = `ONLINE (HF YOLO11x${dev})`;
                this.statusPill.className = 'server-status online';
                this.statusPulse.style.backgroundColor = 'var(--accent-green)';
            }
        } catch (e) {
            this.statusPill.textContent = 'STANDBY';
            this.statusPill.className = 'server-status offline';
        }
    }

    playShutterFeedback() {
        // Haptic feedback
        if (navigator.vibrate) {
            try { navigator.vibrate([40, 50, 40]); } catch (e) {}
        }

        // Visual flash
        if (this.shutterFlash) {
            this.shutterFlash.classList.add('flash');
            setTimeout(() => this.shutterFlash.classList.remove('flash'), 120);
        }

        // Web Audio Synthesized Camera Click
        try {
            if (!this.audioCtx) {
                this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            }
            if (this.audioCtx.state === 'suspended') {
                this.audioCtx.resume();
            }
            const osc = this.audioCtx.createOscillator();
            const gain = this.audioCtx.createGain();
            osc.type = 'sine';
            osc.frequency.setValueAtTime(800, this.audioCtx.currentTime);
            osc.frequency.exponentialRampToValueAtTime(200, this.audioCtx.currentTime + 0.08);
            gain.gain.setValueAtTime(0.3, this.audioCtx.currentTime);
            gain.gain.linearRampToValueAtTime(0.01, this.audioCtx.currentTime + 0.08);
            osc.connect(gain);
            gain.connect(this.audioCtx.destination);
            osc.start();
            osc.stop(this.audioCtx.currentTime + 0.09);
        } catch (e) {}
    }

    toggleAutoCapture() {
        this.setAutoCaptureState(!this.autoCaptureEnabled);
    }

    setAutoCaptureState(enabled) {
        this.autoCaptureEnabled = enabled;
        this.chkAutoCapture.checked = enabled;
        if (enabled) {
            this.btnAutoToggle.classList.add('active');
            this.lblAutoMode.textContent = 'AUTO-CAP: ON';
            this.showToast('Auto-Capture: ON 🤖');
        } else {
            this.btnAutoToggle.classList.remove('active');
            this.lblAutoMode.textContent = 'AUTO-CAP: OFF';
            this.showToast('Auto-Capture: OFF (Manual Only) 📷');
            this.reticleBox.classList.remove('leaf-aligned');
            this.reticleStatusText.textContent = 'ALIGN LEAF INSIDE TARGET';
        }
    }

    async startCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            const isHttps = window.location.protocol === 'https:';
            let msg = 'Live video streaming requires a Secure Context (HTTPS). ';
            if (!isHttps) {
                msg += `Please connect via https://${window.location.host} or use the "Take Photo with Camera" option.`;
            } else {
                msg += 'Please ensure camera permissions are allowed in browser settings.';
            }
            alert(msg);
            return;
        }

        try {
            this.showToast('Starting rear camera...');
            const constraints = {
                audio: false,
                video: {
                    facingMode: { ideal: this.currentFacingMode },
                    width: { ideal: 1280, max: 1920 },
                    height: { ideal: 720, max: 1080 }
                }
            };

            if (this.stream) {
                this.stream.getTracks().forEach(t => t.stop());
            }

            this.stream = await navigator.mediaDevices.getUserMedia(constraints);
            this.video.srcObject = this.stream;
            this.video.style.display = 'block';
            this.photoView.style.display = 'none';
            this.isStaticPhoto = false;

            await this.video.play();

            this.overlay.classList.add('hidden');
            this.resizeCanvas();
            this.startInferenceLoop();
            this.showToast('Live rear camera active 🌿');
        } catch (err) {
            console.error('Camera error:', err);
            alert(`Camera access error: ${err.message || err}.\nTip: Try the "Take Photo with Camera" button.`);
        }
    }

    async handleNativePhoto(event) {
        const file = event.target.files[0];
        if (!file) return;

        this.showToast('Uploading photo to laptop GPU server...');
        this.overlay.classList.add('hidden');

        const reader = new FileReader();
        reader.onload = async (e) => {
            this.photoView.src = e.target.result;
            this.photoView.style.display = 'block';
            this.video.style.display = 'none';
            this.isStaticPhoto = true;

            if (this.stream) {
                this.stream.getTracks().forEach(t => t.stop());
            }

            // Send photo to full capture endpoint on laptop
            const formData = new FormData();
            formData.append('file', file);
            formData.append('conf', this.confThreshold.toString());
            formData.append('auto_capture', 'false');

            const t0 = performance.now();
            try {
                const response = await fetch('/api/capture', {
                    method: 'POST',
                    body: formData
                });

                if (response.ok) {
                    const data = await response.json();
                    this.handleInferenceResult(data, performance.now() - t0);
                    this.resizeCanvas();
                    this.renderDetections();
                    this.displayCaptureResult(data, false);
                } else {
                    this.showToast('Server capture error');
                }
            } catch (err) {
                this.showToast('Server connection error');
            }
        };
        reader.readAsDataURL(file);
    }

    async toggleCamera() {
        this.currentFacingMode = (this.currentFacingMode === 'environment') ? 'user' : 'environment';
        await this.startCamera();
    }

    toggleFreeze() {
        if (this.isStaticPhoto) {
            this.showToast('Tap NATIVE to take another picture');
            return;
        }
        this.isFrozen = !this.isFrozen;
        const label = document.getElementById('label-freeze');
        if (this.isFrozen) {
            this.video.pause();
            label.textContent = 'RESUME';
            this.btnFreeze.style.borderColor = 'var(--accent-cyan)';
            this.showToast('Stream Paused ⏸️');
        } else {
            this.video.play();
            label.textContent = 'PAUSE';
            this.btnFreeze.style.borderColor = 'var(--border-glass)';
            this.showToast('Scanning Resumed ▶️');
        }
    }

    toggleSettings(open) {
        if (open) {
            this.settingsDrawer.classList.add('open');
        } else {
            this.settingsDrawer.classList.remove('open');
        }
    }

    resizeCanvas() {
        if (this.isStaticPhoto && this.photoView.clientWidth) {
            this.canvas.width = this.photoView.clientWidth;
            this.canvas.height = this.photoView.clientHeight;
        } else if (this.video.clientWidth) {
            this.canvas.width = this.video.clientWidth;
            this.canvas.height = this.video.clientHeight;
        }
    }

    startInferenceLoop() {
        if (this.isScanning) return;
        this.isScanning = true;

        const scanStep = async () => {
            if (this.isScanning && !this.isFrozen && !this.isProcessingFrame && !this.isStaticPhoto && !this.isCapturing) {
                await this.processFrame();
            }
            if (!this.isStaticPhoto) {
                setTimeout(scanStep, this.scanIntervalMs);
            }
        };

        scanStep();
        this.renderLoop();
    }

    async processFrame() {
        if (!this.video.videoWidth || !this.video.videoHeight || this.video.paused) return;

        this.isProcessingFrame = true;
        const tStart = performance.now();

        try {
            const targetDim = 640;
            const aspect = this.video.videoWidth / this.video.videoHeight;
            let capW = targetDim;
            let capH = Math.round(targetDim / aspect);

            this.captureCanvas.width = capW;
            this.captureCanvas.height = capH;
            this.captureCtx.drawImage(this.video, 0, 0, capW, capH);

            const blob = await new Promise(resolve => this.captureCanvas.toBlob(resolve, 'image/jpeg', 0.80));
            const formData = new FormData();
            formData.append('file', blob, 'frame.jpg');
            formData.append('conf', this.confThreshold.toString());

            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });

            if (response.ok) {
                const data = await response.json();
                this.handleInferenceResult(data, performance.now() - tStart);
            }
        } catch (err) {
            // Silently handle frame latency spikes
        } finally {
            this.isProcessingFrame = false;
        }
    }

    handleInferenceResult(data, roundTripMs) {
        if (!data.success) return;

        this.currentPredictions = data.predictions || [];
        const count = this.currentPredictions.length;

        this.valLeafCount.textContent = count;
        this.valLatency.textContent = `${Math.round(data.latency_ms || roundTripMs)} ms`;

        let topConf = 0;
        for (const p of this.currentPredictions) {
            if (p.confidence > topConf) topConf = p.confidence;
        }
        this.valTopConf.textContent = count > 0 ? `${(topConf * 100).toFixed(0)}%` : '--%';

        this.fpsCounter++;
        const now = performance.now();
        if (now - this.fpsLastTime >= 1000) {
            this.currentFps = Math.round((this.fpsCounter * 1000) / (now - this.fpsLastTime));
            this.valFps.textContent = `${this.currentFps} FPS`;
            this.fpsCounter = 0;
            this.fpsLastTime = now;
        }

        // =========================================================================
        // Auto-Capture Decision Engine
        // =========================================================================
        if (this.autoCaptureEnabled && !this.isCapturing && !this.isFrozen && !this.isStaticPhoto) {
            const timeSinceLastCapture = now - this.lastCaptureTime;

            if (count > 0 && topConf >= this.autoCaptureConfGate) {
                this.consecutiveHits++;
                this.reticleBox.classList.add('leaf-aligned');
                this.reticleStatusText.textContent = `LEAF LOCKED (${(topConf * 100).toFixed(0)}%)`;

                if (this.consecutiveHits >= 2 && timeSinceLastCapture >= this.autoCaptureCooldownMs) {
                    this.triggerCapture(true);
                }
            } else {
                this.consecutiveHits = 0;
                this.reticleBox.classList.remove('leaf-aligned');
                this.reticleStatusText.textContent = 'ALIGN LEAF INSIDE TARGET';
            }
        }
    }

    async triggerCapture(isAuto = false) {
        if (this.isCapturing) return;
        this.isCapturing = true;
        this.lastCaptureTime = performance.now();
        this.consecutiveHits = 0;

        this.playShutterFeedback();
        this.showToast(isAuto ? 'Auto-Capturing leaf ROI... 🌿' : 'Capturing photo... 📸');

        try {
            // Grab highest available resolution frame
            const srcEl = this.isStaticPhoto ? this.photoView : this.video;
            const capW = srcEl.videoWidth || srcEl.naturalWidth || srcEl.clientWidth || 1280;
            const capH = srcEl.videoHeight || srcEl.naturalHeight || srcEl.clientHeight || 720;

            this.captureCanvas.width = capW;
            this.captureCanvas.height = capH;
            this.captureCtx.drawImage(srcEl, 0, 0, capW, capH);

            const blob = await new Promise(resolve => this.captureCanvas.toBlob(resolve, 'image/jpeg', 0.95));
            const formData = new FormData();
            formData.append('file', blob, 'capture.jpg');
            formData.append('conf', this.confThreshold.toString());
            formData.append('auto_capture', isAuto ? 'true' : 'false');

            const response = await fetch('/api/capture', {
                method: 'POST',
                body: formData
            });

            if (response.ok) {
                const data = await response.json();
                this.displayCaptureResult(data, isAuto);
            } else {
                this.showToast('Server capture processing failed');
            }
        } catch (err) {
            console.error('Capture upload error:', err);
            this.showToast('Connection error to laptop server');
        } finally {
            this.isCapturing = false;
        }
    }

    displayCaptureResult(data, isAuto) {
        if (!data.success) return;

        // Populate modal with response data
        this.capModeLabel.textContent = isAuto ? 'AUTO CAPTURED' : 'MANUAL CAPTURE';
        this.capLeafCount.textContent = data.leaf_count || 0;
        
        let topConf = 0;
        if (data.predictions && data.predictions.length > 0) {
            topConf = data.predictions[0].confidence;
        }
        this.capConfVal.textContent = topConf > 0 ? `${(topConf * 100).toFixed(1)}%` : '--%';
        this.capLatencyVal.textContent = `${Math.round(data.latency_ms || 0)} ms`;

        if (data.primary_crop_base64) {
            this.capCropImg.src = data.primary_crop_base64;
            this.capCropImg.style.display = 'block';
        } else {
            this.capCropImg.style.display = 'none';
        }

        if (data.saved_files && data.saved_files.crops && data.saved_files.crops.length > 0) {
            this.capSavePath.textContent = `Saved: ${data.saved_files.crops[0]}`;
        } else {
            this.capSavePath.textContent = 'Saved to Cloud Server (outputs/captures/)';
        }

        // Show result card
        this.captureCardOverlay.classList.remove('hidden');

        // Auto-dismiss after 4.5 seconds so user can continue scanning smoothly
        if (this.autoDismissTimer) clearTimeout(this.autoDismissTimer);
        this.autoDismissTimer = setTimeout(() => {
            this.hideCaptureCard();
        }, 4500);

        this.showToast(`Saved ${data.leaf_count} leaf crops to server! 💾`);
    }

    hideCaptureCard() {
        if (this.autoDismissTimer) clearTimeout(this.autoDismissTimer);
        this.captureCardOverlay.classList.add('hidden');
    }

    renderLoop() {
        if (!this.isStaticPhoto) {
            this.renderDetections();
            requestAnimationFrame(() => this.renderLoop());
        }
    }

    renderDetections() {
        const W = this.canvas.width;
        const H = this.canvas.height;
        this.ctx.clearRect(0, 0, W, H);

        if (!this.showBoxes || this.currentPredictions.length === 0) return;

        for (const pred of this.currentPredictions) {
            if (pred.confidence < this.confThreshold) continue;

            const [nx1, ny1, nx2, ny2] = pred.box_norm;
            const bx1 = nx1 * W;
            const by1 = ny1 * H;
            const bw = (nx2 - nx1) * W;
            const bh = (ny2 - ny1) * H;
            const conf = pred.confidence;

            const isHighConf = conf >= 0.55;
            const color = isHighConf ? '#00ff88' : '#00e5ff';

            this.ctx.save();
            this.ctx.strokeStyle = color;
            this.ctx.lineWidth = Math.max(2, Math.round(W / 250));
            this.ctx.shadowColor = color;
            this.ctx.shadowBlur = 8;
            this.ctx.strokeRect(bx1, by1, bw, bh);

            const cornerLen = Math.min(bw, bh) * 0.25;
            this.ctx.lineWidth = this.ctx.lineWidth + 1.5;
            this.ctx.beginPath();
            this.ctx.moveTo(bx1, by1 + cornerLen);
            this.ctx.lineTo(bx1, by1);
            this.ctx.lineTo(bx1 + cornerLen, by1);

            this.ctx.moveTo(bx1 + bw - cornerLen, by1);
            this.ctx.lineTo(bx1 + bw, by1);
            this.ctx.lineTo(bx1 + bw, by1 + cornerLen);

            this.ctx.moveTo(bx1, by1 + bh - cornerLen);
            this.ctx.lineTo(bx1, by1 + bh);
            this.ctx.lineTo(bx1 + cornerLen, by1 + bh);

            this.ctx.moveTo(bx1 + bw - cornerLen, by1 + bh);
            this.ctx.lineTo(bx1 + bw, by1 + bh);
            this.ctx.lineTo(bx1 + bw, by1 + bh - cornerLen);
            this.ctx.stroke();
            this.ctx.restore();

            if (this.showLabels) {
                const tagText = `Leaf ${(conf * 100).toFixed(0)}%`;
                this.ctx.font = 'bold 12px "JetBrains Mono", monospace';
                const tagWidth = this.ctx.measureText(tagText).width + 10;
                const tagHeight = 20;
                const tagY = Math.max(tagHeight, by1) - 4;

                this.ctx.fillStyle = 'rgba(10, 14, 20, 0.85)';
                this.ctx.fillRect(bx1, tagY - tagHeight + 4, tagWidth, tagHeight);

                this.ctx.fillStyle = color;
                this.ctx.fillText(tagText, bx1 + 5, tagY);
            }
        }
    }

    showToast(msg) {
        this.toastEl.textContent = msg;
        this.toastEl.classList.add('show');
        setTimeout(() => this.toastEl.classList.remove('show'), 2500);
    }
}

window.addEventListener('DOMContentLoaded', () => {
    window.leafScanner = new MobileLeafScanner();
});
