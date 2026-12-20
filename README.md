<p align="center">
  <img src="static/tanjo_logo.jpg" alt="TanJo Labs" width="320" />
</p>

<h1 align="center">MedicEYE — Local-First Edge-AI Floor Hazard Detection</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Raspberry%20Pi%205%20%2B%20Hailo--8L-7c3aed" alt="Platform" />
  <img src="https://img.shields.io/badge/Backend-FastAPI-009688" alt="Backend" />
  <img src="https://img.shields.io/badge/Inference-INT8%20YOLOv8n%20(13%20TOPS)-2563eb" alt="Inference" />
  <img src="https://img.shields.io/badge/Cloud%20Upload-Zero%20(100%25%20Local%20LAN)-16a34a" alt="Zero Cloud" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-slate" alt="License" />
</p>

**Engineered by TanJo Labs**
<img width="2875" height="1501" alt="{EB367898-933A-4CFA-9E79-A6F6B6EE5E01}" src="https://github.com/user-attachments/assets/edc905fd-1717-4934-bd0b-ee20c74cbaff" />


MedicEYE is a 100% on-premise computer vision and facility dispatch system built on **Raspberry Pi 5 (8GB)** and the **Hailo-8L (13 TOPS) NPU**. Designed for high-traffic indoor corridors—such as hospitals, clinics, and commercial lobbies—it detects **wet floor hazards** (transparent water spills, colored liquids, surface sheen/stains) and **floor litter** in real time, then dispatches photo-verified cleanup tickets to housekeeping staff over an isolated local LAN with **zero cloud video upload**.

> **Project Origin:** Evolved from TanJo Labs' outdoor edge-vision platform ([CivicEye 360](https://github.com/Tanmay-J10/civiceye360)) and architected as a turnkey clinical corridor pilot. Open-sourced here as a complete hardware/software reference design, including compiled Hailo-8L weights (`mediceye_yolov8n.hef`), validation benchmarks, and the dual-role FastAPI web portal.

---

## Live Demo

* **Demo Video:** [Watch `mediceye.mp4`](./mediceye.mp4) *(Tip: edit `README.md` on GitHub and drag-and-drop `mediceye.mp4` directly here to replace this link with an inline playable video player.)*

---

## Core Features

* **100% On-Premise Edge Inference:** Runs locally inside a ~15W–25W total power envelope with zero recurring cloud, GPU, or SaaS dependencies.
* **Privacy-First Scope:** Detects strictly floor-level environmental classes (`Wet Hazard`, `Floor Litter`). No facial recognition, personal identity tracking, or audio recording.
* **Multi-Camera Round-Robin Pipeline:** A single-VDevice scheduler alternates frames across a primary hub camera (`CAM-01`) and a LAN MJPEG stream (`CAM-02`, e.g., Raspberry Pi Zero 2 W) using threaded latest-frame buffers to prevent OpenCV queue lag and VDevice contention.
* **Persistence Filtering Engine:** Suppresses transient reflections and passing foot traffic by requiring sustained dwell (`15s` default; configurable via env) before logging a confirmed incident, paired with active-ticket cooldown suppression.
* **Dual Role-Based Web Portals (FastAPI + WebSockets):**
  * **Admin Command Console (Desktop/Laptop):** Live MJPEG streams with bounding boxes, Freeze Frame, Instant Snapshot, 10 FPS / 5-minute RAM rewind scrubber, interactive floor hazard map, local snapshot archive, analytics view, and one-click CSV audit export.
  * **Floor Keeper Portal (iPad/Tablet):** Split-screen live floor map + zoomable photo ticket cards with touch controls: **On My Way**, **Mark Clean**, and **Waste Not Present** (logs false-alarm feedback).

---

## System Architecture

```text
[CAM-01: Primary USB/V4L2 Camera] ────┐
[CAM-02: Pi Zero 2 W LAN MJPEG] ──────┼─► Raspberry Pi 5 (8GB) + Hailo-8L (13 TOPS)
                                      │      ├── HailoRT INT8 Inference (models/mediceye_yolov8n.hef)
                                      │      ├── Single-VDevice Round-Robin Scheduler
                                      │      ├── Persistence Timer + 10 FPS / 5-Min RAM Rewind
                                      │      ├── Local Snapshot & JSON Incident Archive
                                      │      └── FastAPI Server (server.py · Port 8000)
                                      │            └── templates/mediceye_dashboard.html
                                      │                  ├── Admin Command Console
                                      │                  └── Floor Keeper Portal (iPad)
```

---

## Verified Benchmarks & Model Metrics

### Hailo-8L Silicon Benchmark (`hailortcli benchmark`)
* **Model Artifact:** `models/mediceye_yolov8n.hef` (`10.7 MB`, `HAILO8L`, INT8 quantized via Hailo DFC v3.34.0, Multi-Context: 4, `640×640×3 UINT8` input, 6 raw YOLOv8n detection heads decoded via Python NMS)
* **Single-Stream Hardware Throughput (`hw_only` / streaming):** `98.29 FPS` *(synthetic single-stream hardware benchmark; confirms zero PCIe Gen 3 bottleneck)*
* **Pure NPU Forward-Pass Latency (`hw`):** `9.53 ms` *(excludes camera capture, LAN transport, and Python NMS post-processing)*
* **Multi-Camera Operating Budget:** Sharing a single Hailo-8L across 3 concurrent feeds after capture and decode overhead delivers a stable **~15–20 FPS per camera**, which is ample for stationary floor hazards.

### Pre-Site Calibration Baseline (50-Epoch YOLOv8n)
* **mAP50:** `0.677` | **mAP50-95:** `0.450` across `spill`, `stain` (unified at runtime into `Wet Hazard`), and `litter` prior to site-specific tile/glare calibration.

### Training & Validation Curves

<p align="center">
  <img src="benchmarks/results.svg" alt="YOLOv8n Training & Loss Curves" width="900" />
</p>

| Precision-Recall Curve | Normalized Confusion Matrix |
|---|---|
| ![Precision-Recall Curve](benchmarks/BoxPR_curve.svg) | ![Normalized Confusion Matrix](benchmarks/confusion_matrix_normalized.svg) |

| F1-Confidence Curve | Dataset Class Distribution |
|---|---|
| ![F1 Curve](benchmarks/BoxF1_curve.svg) | ![Labels Distribution](benchmarks/labels.jpg) |

<details>
<summary><strong>More Evaluation Curves (Precision, Recall & Raw Confusion Matrix)</strong></summary>

| Precision Curve | Recall Curve |
|---|---|
| ![Precision Curve](benchmarks/BoxP_curve.svg) | ![Recall Curve](benchmarks/BoxR_curve.svg) |

![Raw Confusion Matrix](benchmarks/confusion_matrix.svg)

</details>

### Validation Prediction Samples

| Validation Batch 0 | Validation Batch 1 |
|---|---|
| ![Validation Batch 0 Predictions](benchmarks/val_batch0_pred.jpg) | ![Validation Batch 1 Predictions](benchmarks/val_batch1_pred.jpg) |

<p align="center">
  <img src="benchmarks/val_batch2_pred.jpg" alt="Validation Batch 2 Predictions" width="720" />
</p>

---

## Implementation Status vs. Roadmap

| Capability | Status | Details |
|---|---|---|
| Hailo-8L INT8 Inference (`mediceye_yolov8n.hef`) | **Implemented** | 640×640 multi-context HEF with 6-output Python NMS decoding |
| Multi-Camera Single-VDevice Scheduler | **Implemented** | Direct Pi 5 V4L2 camera + LAN MJPEG stream (`CAM-02`) |
| Continuous Dwell Persistence & Cooldown | **Implemented** | 15s default dwell confirmation, `spill`+`stain` merge, cooldown suppression |
| 10 FPS / 5-Min RAM Rewind & Local Archive | **Implemented** | Rolling in-memory clip rewind + local JPG snapshots & JSON logging |
| Admin Console & iPad Floor Keeper Portals | **Implemented** | Role-based login, live SVG floor map, zoomable tickets, CSV export |
| Stage-2 `EfficientNet-B0` Secondary Verifier | **Roadmap** | Crop-level verification trained on site dismissals toward a 96% future production target |
| Existing IP Camera RTSP Ingestion | **Roadmap** | Direct VLAN RTSP stream ingestion for multi-floor scaling |

---

## Repository Structure

```text
MedicEYE/
├── server.py                            # FastAPI backend, Hailo-8L inference, persistence & APIs
├── templates/
│   └── mediceye_dashboard.html          # Single-page Admin Console & iPad Floor Keeper UI
├── static/
│   └── tanjo_logo.jpg                   # TanJo Labs branding asset
├── models/
│   └── mediceye_yolov8n.hef             # Compiled INT8 Hailo-8L model (10.7 MB)
├── benchmarks/                          # 50-epoch YOLOv8n training curves, confusion matrix & val samples
├── mediceye.mp4                         # Demo walkthrough video
├── requirements.txt                     # Python dependencies
├── LICENSE                              # License file
└── README.md
```

---

## Quick Start

### 1. Prerequisites
* Raspberry Pi 5 running **Raspberry Pi OS (64-bit Bookworm)** with PCIe Gen 3 enabled
* HailoRT and `hailo-all` installed (`hailortcli fw-control identify` detects `HAILO8L`)
* Python 3.11+

### 2. Install & Configure
```bash
git clone [https://github.com/Tanmay-J10/MedicEYE.git](https://github.com/Tanmay-J10/MedicEYE.git)
cd MedicEYE

python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install -r requirements.txt
```

Set your credentials and camera sources via environment variables (or a local `.env` file):
```bash
export MEDICEYE_ADMIN_PASSWORD="your-admin-password"
export MEDICEYE_KEEPER_PASSWORD="your-keeper-password"
export MEDICEYE_CAM1_SOURCE="0"
export MEDICEYE_CAM2_URL=""   # Optional Pi Zero 2 W MJPEG URL
```

### 3. Run Locally
```bash
python3 server.py
```

Open on any device connected to the local LAN:
* **MedicEYE Portal (Admin Console & Floor Keeper):** `http://<pi-ip>:8000/`

Select either **Admin Console** or **Floor Keeper (iPad)** on the sign-in screen.

---
## Engineering Evolution: CivicEye 360 → MedicEYE

MedicEYE builds upon the engineering foundation established during the development of **CivicEye 360**, an Edge AI-based infrastructure inspection platform. While both projects address different real-world problems, they share a common engineering philosophy: bringing computer vision and AI inference closer to the physical environment through locally processed, hardware-accelerated systems.

Rather than being a direct continuation or a repackaging of CivicEye 360, MedicEYE represents an adaptation of these engineering principles to a new operational environment.

### What Carried Forward

The experience gained from CivicEye 360 informed several foundational decisions in MedicEYE:

- **Edge AI Architecture:** Continued use of Raspberry Pi 5 and Hailo-8L acceleration to perform inference locally rather than relying on cloud-based processing.
- **Computer Vision Pipeline:** Building upon YOLO-based object detection workflows, model training, optimization and deployment through the Hailo execution environment.
- **Hardware-Software Integration:** Applying lessons from integrating cameras, embedded compute and real-time processing into a cohesive system.
- **Local-First Processing:** Maintaining a design philosophy where image processing and operational data handling remain within the deployment environment.

### What Evolved

| CivicEye 360 | MedicEYE |
|---|---|
| Mobile robotic inspection | Stationary multi-camera monitoring |
| Outdoor infrastructure hazards | Indoor wet-floor and litter detection |
| GPS-based spatial localization | Floor-plan-based incident localization |
| Object detection and severity estimation | Temporal persistence and incident verification |
| Municipal repair assessment | Housekeeping task management |
| Command-oriented monitoring | Role-based operational dashboards |

### New Engineering Contributions in MedicEYE

MedicEYE extends beyond object detection by introducing an operational incident-management layer:

1. **Temporal Persistence Filtering:** Evaluates detections over time to reduce transient false alarms before creating incidents.
2. **Multi-Camera Orchestration:** Implements camera scheduling and frame management to support multiple video sources on resource-constrained edge hardware.
3. **Incident Lifecycle Management:** Connects AI detections to actionable housekeeping tickets and tracks their resolution.
4. **Role-Based Interfaces:** Provides separate operational interfaces for administrators and housekeeping personnel.
5. **Privacy-Conscious Deployment:** Keeps video processing local, reducing dependence on external cloud infrastructure.

### The Broader Engineering Direction

Together, CivicEye 360 and MedicEYE demonstrate the application of a common Edge AI engineering foundation across two distinct domains: outdoor civic infrastructure and indoor healthcare facility safety.

The progression reflects a shift from building an intelligent inspection system to developing an end-to-end operational platform where AI detections can trigger, track and verify real-world actions.

**CivicEye 360 established the foundation. MedicEYE expands its application.**
---
## Enterprise Deployment Note

In large hospital chains operating locked-down proprietary VMS ecosystems (e.g., encrypted enterprise CCTV VLANs and strict rogue-AP policies), introducing standalone Wi-Fi routers or uncertified third-party appliances typically faces corporate IT/compliance restrictions regardless of local-only architecture. This repository is best suited for **mid-sized clinics, standalone facilities, commercial buildings, campus labs, or edge-AI R&D teams** looking for a reproducible, low-cost local vision pipeline.

---

## License

See [LICENSE](LICENSE) for full license terms.
