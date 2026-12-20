# MedicEYE — Local-First Edge-AI Floor Hazard Detection

![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%205%20%2B%20Hailo--8L-7c3aed)
![Backend](https://img.shields.io/badge/Backend-FastAPI-009688)
![Inference](https://img.shields.io/badge/Inference-INT8%20YOLOv8n%20(13%20TOPS)-2563eb)
![Cloud](https://img.shields.io/badge/Cloud%20Upload-Zero%20(100%25%20Local%20LAN)-16a34a)
![License](https://img.shields.io/badge/License-MIT-slate)

**Engineered by TanJo Labs**

MedicEYE is a 100% on-premise computer vision and facility dispatch system built on **Raspberry Pi 5 (8GB)** and the **Hailo-8L (13 TOPS) NPU**. Designed for high-traffic indoor corridors—such as hospitals, clinics, and commercial lobbies—it detects **wet floor hazards** (transparent water spills, colored liquids, surface sheen/stains) and **floor litter** in real time, then dispatches photo-verified cleanup tickets to housekeeping staff over an isolated local LAN with **zero cloud video upload**.

> **Project Origin:** Evolved from TanJo Labs' outdoor edge-vision platform (*CivicEye V1*) and architected as a turnkey 3-zone clinical corridor pilot. Open-sourced here as a complete hardware/software reference design, including compiled Hailo-8L weights, validation curves, and system documentation.

---

## Core Features

* **100% On-Premise Edge Inference:** Runs locally inside a ~15W–25W total power envelope with zero recurring cloud, GPU, or SaaS dependencies.
* **Privacy-First Scope:** Detects strictly floor-level environmental classes (`Wet Hazard`, `Floor Litter`). No facial recognition, personal identity tracking, or audio recording.
* **Multi-Camera Round-Robin Pipeline:** A single-VDevice scheduler alternates frames across a primary hub camera and wireless Raspberry Pi Zero 2 W LAN camera nodes using threaded latest-frame buffers to prevent OpenCV queue lag and VDevice contention.
* **Persistence Filtering Engine:** Suppresses transient reflections and passing foot traffic by requiring sustained spatial dwell (15s demo default; configurable up to 120s) before promoting a detection into a logged incident, paired with active-ticket deduplication.
* **Dual Role-Based Web Portals (FastAPI):**
  * **Admin Command Console (Desktop/Laptop):** Live MJPEG streams with bounding boxes, Freeze Frame, Instant Snapshot, 10 FPS / 5-minute RAM CCTV rewind buffer, interactive floor hazard map, local HDD snapshot archive, and one-click CSV audit export.
  * **Floor Keeper Portal (iPad/Tablet):** Split-screen live floor map + zoomable photo ticket cards with three large touch controls: **On My Way** (timestamps acknowledgment), **Mark Clean** (logs Mean Time to Clean), and **Waste Not Present** (dismisses false alarms and logs hard-negative calibration samples).

---

## System Architecture

```text
[Zone 1: Primary Hub Camera] ─────────┐
[Zone 2: Pi Zero 2 W (LAN MJPEG)] ────┼─► Raspberry Pi 5 (8GB) + Hailo-8L (13 TOPS)
[Zone 3: Pi Zero 2 W (LAN MJPEG)] ────┘      ├── HailoRT INT8 Inference (mediceye_yolov8n.hef)
                                             ├── Single-VDevice Round-Robin Scheduler
                                             ├── Persistence Engine + 10 FPS / 5-Min RAM Rewind
                                             ├── Local 1TB USB HDD (Incident Snapshots & Logs)
                                             └── FastAPI Server (server.py · Port 8000)
                                                   ├── Admin Command Console (Desktop)
                                                   └── Floor Keeper Portal (iPad / Tablet)
```

---

## Verified Benchmarks & Model Metrics

### Hailo-8L Silicon Benchmark (`hailortcli benchmark`)
* **Model Artifact:** `mediceye_yolov8n.hef` (`11 MB`, `HAILO8L`, INT8 quantized via Hailo DFC v3.34.0, Multi-Context: 4, `640×640×3 UINT8` input, 6 raw YOLOv8n detection heads decoded via Python NMS)
* **Single-Stream Hardware Throughput (`hw_only` / streaming):** `98.29 FPS` *(synthetic single-stream hardware benchmark; confirms zero PCIe Gen 3 bottleneck)*
* **Pure NPU Forward-Pass Latency (`hw`):** `9.53 ms` *(excludes camera capture, LAN transport, and Python NMS post-processing)*
* **Multi-Camera Operating Budget:** Sharing a single Hailo-8L across 3 concurrent feeds after capture and decode overhead delivers a stable **~15–20 FPS per camera**, which is ample for stationary floor hazards.

### Pre-Site Calibration Baseline (50-Epoch YOLOv8n)
* **mAP50:** `0.677` | **mAP50-95:** `0.450` across `spill`, `stain` (unified at runtime into `Wet Hazard`), and `litter` prior to site-specific tile/glare calibration.
* Evaluation curves (`results.svg`, `BoxPR_curve.svg`, `BoxP_curve.svg`, `BoxR_curve.svg`, `BoxF1_curve.svg`, `confusion_matrix_normalized.svg`) and validation prediction samples are located in [`docs/benchmarks/`](docs/benchmarks/).

---


## Implementation Status vs. Roadmap

| Capability | Status | Details |
|---|---|---|
| Hailo-8L INT8 Inference (`mediceye_yolov8n.hef`) | **Implemented** | 640×640 multi-context HEF with Python NMS decoding |
| Multi-Camera Single-VDevice Scheduler | **Implemented** | Direct Pi 5 camera + wireless Pi Zero 2 W MJPEG nodes |
| Continuous Dwell Persistence & Deduplication | **Implemented** | 15s default dwell confirmation, `spill`+`stain` merge, cooldown suppression |
| 10 FPS / 5-Min RAM Rewind & HDD Archiver | **Implemented** | Rolling in-memory clip rewind + local snapshot & SQLite/JSON logging |
| Admin Console & iPad Floor Keeper Portals | **Implemented** | Role-based persistent login, live floor map, zoomable tickets, CSV export |
| Unattended Power-Loss Recovery | **Implemented** | Linux `systemd` auto-start service |
| Pedestrian Occlusion Grace & Zone Tracking | **Roadmap** | 3–5s occlusion tolerance so foot traffic crossing a spill does not reset dwell |
| Stage-2 `EfficientNet-B0` Secondary Verifier | **Roadmap** | Crop-level verification trained on site dismissals toward a 96% future production target |
| Existing IP Camera RTSP Ingestion | **Roadmap** | Direct VLAN RTSP stream ingestion for multi-floor scaling |

---

## Reference Hardware Bill of Materials (3-Zone Kit)

| Component | Qty | Role |
|---|---|---|
| Raspberry Pi 5 (8GB) + Active Cooler + 27W PSU + Case + 128GB High-Endurance SD | 1 | Primary local AI hub, FastAPI orchestrator & RAM rewind host |
| Official Raspberry Pi AI HAT+ (Hailo-8L, 13 TOPS) | 1 | Dedicated PCIe Gen 3 edge NPU |
| Raspberry Pi Camera Module 3 (or HD USB Webcam) + Cable | 1 | Direct optical feed (Zone 1 — Corridor A) |
| Raspberry Pi Zero 2 W + Camera Module + PSU + Mount | 2 | Wireless LAN 640×480 MJPEG nodes (Zones 2 & 3 — Corridor B & Lift Lobby) |
| 1TB External USB HDD | 1 | Local archival storage for confirmed hazard snapshots & audit logs |
| Dedicated Local LAN Router | 1 | Air-gapped pilot network linking camera nodes and staff portals |

---

## Repository Structure

```text
mediceye-edge-ai/
├── server.py                  # FastAPI backend, VDevice scheduler, persistence engine & APIs
├── templates/                 # Admin Command Console & iPad Floor Keeper web UIs
├── static/                    # Frontend assets & generic floorplan SVG
├── node_streamer/             # Lightweight MJPEG streamer script for Pi Zero 2 W nodes
├── models/
│   └── mediceye_yolov8n.hef   # Compiled INT8 Hailo-8L model (11 MB)
├── docs/
│   ├── MedicEYE_Architecture_Overview.pptx
│   └── benchmarks/            # Training curves, confusion matrix & validation batch samples
├── .env.example               # Template for local credentials, camera URLs & paths
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Prerequisites
* Raspberry Pi 5 running **Raspberry Pi OS (64-bit Bookworm)** with PCIe Gen 3 enabled
* HailoRT and `hailo-all` installed (`hailortcli fw-control identify` detects `HAILO8L`)
* Python 3.11+

### 2. Install & Configure
```bash
git clone [https://github.com/](https://github.com/)<your-username>/mediceye-edge-ai.git
cd mediceye-edge-ai

python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env to set portal credentials, camera streams, and local HDD mount path
```

### 3. Run Locally
```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Open on any device connected to the local LAN:
* **Admin Command Console:** `http://<pi-ip>:8000/admin`
* **Floor Keeper Portal (iPad/Tablet):** `http://<pi-ip>:8000/keeper`

---

## Enterprise Deployment Note

In large hospital chains operating locked-down proprietary VMS ecosystems (e.g., encrypted enterprise CCTV VLANs and strict rogue-AP policies), introducing standalone Wi-Fi routers or uncertified third-party appliances typically faces corporate IT/compliance restrictions regardless of local-only architecture. This repository is best suited for **mid-sized clinics, standalone facilities, commercial buildings, campus labs, or edge-AI R&D teams** looking for a reproducible, low-cost local vision pipeline.

---

## License

Released under the **MIT License**. See [LICENSE](LICENSE) for full terms.
