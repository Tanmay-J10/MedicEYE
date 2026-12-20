import asyncio
import json
import os
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from hailo_platform import (
    ConfigureParams,
    FormatType,
    HEF,
    HailoStreamInterface,
    InferVStreams,
    InputVStreamParams,
    OutputVStreamParams,
    VDevice,
)

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
HEF_PATH = os.environ.get("MEDICEYE_MODEL_PATH", str(BASE_DIR / "models" / "mediceye_yolov8n.hef"))

INCIDENT_DIR = Path(os.environ.get("MEDICEYE_INCIDENT_DIR", str(BASE_DIR / "incidents")))
INCIDENT_DIR.mkdir(parents=True, exist_ok=True)
INCIDENT_DB_PATH = INCIDENT_DIR / "incidents.json"

_raw_cam1 = os.environ.get("MEDICEYE_CAM1_SOURCE", "0").strip()
CAM1_SOURCE = int(_raw_cam1) if _raw_cam1.isdigit() else _raw_cam1
CAM2_URL = os.environ.get("MEDICEYE_CAM2_URL", "").strip()

CONF_THRESHOLD = float(os.environ.get("MEDICEYE_CONF_THRESHOLD", "0.35"))
NMS_IOU_THRESHOLD = float(os.environ.get("MEDICEYE_NMS_IOU_THRESHOLD", "0.45"))
DWELL_SECONDS = float(os.environ.get("MEDICEYE_DWELL_SECONDS", "15.0"))
INCIDENT_COOLDOWN_SEC = float(os.environ.get("MEDICEYE_COOLDOWN_SECONDS", "30.0"))

USERS = {
    os.environ.get("MEDICEYE_ADMIN_USER", "admin").strip().lower(): {
        "password": os.environ.get("MEDICEYE_ADMIN_PASSWORD", "change_me_admin"),
        "role": "admin",
        "name": "Facility Admin",
    },
    os.environ.get("MEDICEYE_KEEPER_USER", "keeper").strip().lower(): {
        "password": os.environ.get("MEDICEYE_KEEPER_PASSWORD", "change_me_keeper"),
        "role": "keeper",
        "name": "Floor Keeper",
    },
}

CAMERA_META = {
    "cam1": {"id": "cam1", "name": "CAM-01", "location": "Clinical Wing A - Main Corridor"},
    "cam2": {"id": "cam2", "name": "CAM-02", "location": "Clinical Wing A - Reception"},
}


# ==========================================
# HAILO-8L YOLOv8n 6-OUTPUT DECODER
# ==========================================
class HailoYOLOv8:
    def __init__(self, hef_path: str):
        self.hef = HEF(hef_path)
        self.vdevice = VDevice()
        configure_params = ConfigureParams.create_from_hef(
            hef=self.hef, interface=HailoStreamInterface.PCIe
        )
        self.network_groups = self.vdevice.configure(self.hef, configure_params)
        self.network_group = self.network_groups[0]
        self.network_group_params = self.network_group.create_params()

        self.input_vstreams_params = InputVStreamParams.make(
            self.network_group, format_type=FormatType.UINT8
        )
        self.output_vstreams_params = OutputVStreamParams.make(
            self.network_group, format_type=FormatType.FLOAT32
        )
        self.input_name = self.hef.get_input_vstream_infos()[0].name
        self.dfl_bins = np.arange(16, dtype=np.float32)

        self.grids = {}
        for size, stride in [(80, 8), (40, 16), (20, 32)]:
            yv, xv = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
            grid = np.stack((xv, yv), axis=-1).reshape(-1, 2).astype(np.float32) + 0.5
            self.grids[size] = (grid, stride)

    @staticmethod
    def letterbox(img: np.ndarray, new_shape: int = 640):
        h, w = img.shape[:2]
        scale = min(new_shape / h, new_shape / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
        top = (new_shape - nh) // 2
        left = (new_shape - nw) // 2
        canvas[top : top + nh, left : left + nw] = resized
        return canvas, scale, left, top

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)

    def decode(self, outputs: Dict[str, np.ndarray], orig_w: int, orig_h: int, scale: float, pad_x: int, pad_y: int):
        by_size = {}
        for arr in outputs.values():
            arr = arr[0]
            h, w, c = arr.shape
            by_size.setdefault(h, {})
            if c == 64:
                by_size[h]["box"] = arr
            elif c == 3:
                by_size[h]["cls"] = arr

        all_boxes, all_scores, all_labels = [], [], []

        for size, pair in by_size.items():
            if "box" not in pair or "cls" not in pair:
                continue
            grid, stride = self.grids[size]
            cls_probs = self._sigmoid(pair["cls"].reshape(-1, 3))

            cls_ids = np.argmax(cls_probs, axis=1)
            scores = cls_probs[np.arange(len(cls_ids)), cls_ids]
            mask = scores >= CONF_THRESHOLD
            if not np.any(mask):
                continue

            box_raw = pair["box"].reshape(-1, 4, 16)[mask]
            ltrb = np.sum(self._softmax(box_raw) * self.dfl_bins, axis=-1)

            g = grid[mask]
            x1 = np.clip(((g[:, 0] - ltrb[:, 0]) * stride - pad_x) / scale, 0, orig_w)
            y1 = np.clip(((g[:, 1] - ltrb[:, 1]) * stride - pad_y) / scale, 0, orig_h)
            x2 = np.clip(((g[:, 0] + ltrb[:, 2]) * stride - pad_x) / scale, 0, orig_w)
            y2 = np.clip(((g[:, 1] + ltrb[:, 3]) * stride - pad_y) / scale, 0, orig_h)

            for i in range(len(x1)):
                raw_cls = int(cls_ids[mask][i])
                label = "Wet Hazard" if raw_cls in (0, 1) else "Litter"
                all_boxes.append([float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])])
                all_scores.append(float(scores[mask][i]))
                all_labels.append(label)

        if not all_boxes:
            return []

        indices = cv2.dnn.NMSBoxes(all_boxes, all_scores, CONF_THRESHOLD, NMS_IOU_THRESHOLD)
        detections = []
        if len(indices) > 0:
            for idx in indices.flatten():
                bx, by, bw, bh = all_boxes[idx]
                detections.append({
                    "label": all_labels[idx],
                    "confidence": round(all_scores[idx], 3),
                    "bbox": [int(bx), int(by), int(bx + bw), int(by + bh)],
                })
        return detections


# ==========================================
# LOW-LATENCY CAMERA STREAM (V4L2 MJPG)
# ==========================================
class CameraStream:
    def __init__(self, cam_id: str, source):
        self.cam_id = cam_id
        self.source = source
        self.frame: Optional[np.ndarray] = None
        self.annotated_frame: Optional[np.ndarray] = None
        self.annotated_jpeg: Optional[bytes] = None
        self.frame_seq = 0
        self.history = deque(maxlen=3000)  # 5 mins at 10 FPS in RAM (~135 MB)
        self.last_hist_ts = 0.0
        self.online = False
        self.frozen = False
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def update_source(self, new_source):
        self.source = new_source
        self.online = False

    def _loop(self):
        cap = None
        active_source = self.source
        while not self.stop_event.is_set():
            if active_source == "" or active_source is None:
                self.online = False
                time.sleep(1.0)
                active_source = self.source
                continue

            if cap is None or not cap.isOpened() or active_source != self.source:
                if cap is not None:
                    cap.release()
                active_source = self.source
                if isinstance(active_source, int):
                    cap = cv2.VideoCapture(active_source, cv2.CAP_V4L2)
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                else:
                    cap = cv2.VideoCapture(active_source)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                if not cap.isOpened():
                    self.online = False
                    time.sleep(3.0)
                    continue

            ret, frame = cap.read()
            if not ret or frame is None:
                self.online = False
                cap.release()
                cap = None
                time.sleep(2.0)
                continue

            if not self.frozen:
                with self.lock:
                    self.frame = frame
                    self.online = True

    def get_frame(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def set_annotated(self, frame: np.ndarray, jpeg_bytes: bytes):
        now = time.time()
        with self.lock:
            self.annotated_frame = frame
            self.annotated_jpeg = jpeg_bytes
            self.frame_seq += 1
            if now - self.last_hist_ts >= 0.1:
                self.last_hist_ts = now
                self.history.append((datetime.now().strftime("%H:%M:%S"), jpeg_bytes))


# ==========================================
# INCIDENT MANAGER (15s CONTINUOUS DWELL)
# ==========================================
class IncidentManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.incidents: List[dict] = []
        self.last_logged: Dict[str, float] = {}
        self.first_seen: Dict[str, float] = {}
        self.last_seen: Dict[str, float] = {}
        self._load()

    def _load(self):
        if INCIDENT_DB_PATH.exists():
            try:
                self.incidents = json.loads(INCIDENT_DB_PATH.read_text())
            except Exception:
                self.incidents = []

    def _save(self):
        INCIDENT_DB_PATH.write_text(json.dumps(self.incidents[:200], indent=2))

    def maybe_record(self, cam_id: str, frame: np.ndarray, detections: List[dict]) -> Optional[dict]:
        if not detections:
            return None
        top = max(detections, key=lambda d: d["confidence"])
        key = f"{cam_id}:{top['label']}"
        now = time.time()

        with self.lock:
            if now - self.last_seen.get(key, 0) > 3.0:
                self.first_seen[key] = now
            self.last_seen[key] = now

            if now - self.first_seen[key] < DWELL_SECONDS:
                return None
            if now - self.last_logged.get(key, 0) < INCIDENT_COOLDOWN_SEC:
                return None

            self.last_logged[key] = now
            self.first_seen[key] = now

            inc_id = f"INC-{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
            filename = f"{inc_id}_{cam_id}.jpg"
            cv2.imwrite(str(INCIDENT_DIR / filename), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

            record = {
                "id": inc_id,
                "camera_id": cam_id,
                "camera_name": CAMERA_META[cam_id]["name"],
                "location": CAMERA_META[cam_id]["location"],
                "hazard_type": top["label"],
                "confidence": top["confidence"],
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "image_url": f"/incidents/{filename}",
                "status": "OPEN",
                "assigned_to": "Unassigned",
                "resolved_by": None,
                "resolved_at": None,
            }
            self.incidents.insert(0, record)
            self._save()
            return record

    def update_status(self, inc_id: str, status: str, actor: str = "Staff") -> Optional[dict]:
        with self.lock:
            for inc in self.incidents:
                if inc["id"] == inc_id:
                    inc["status"] = status
                    if status in ("DISPATCHED", "IN_PROGRESS"):
                        inc["assigned_to"] = actor
                    if status in ("RESOLVED", "FALSE_ALARM"):
                        inc["resolved_by"] = actor
                        inc["resolved_at"] = datetime.now().isoformat(timespec="seconds")
                    self._save()
                    return inc
        return None


# ==========================================
# FASTAPI APP & INFERENCE WORKER
# ==========================================
app = FastAPI(title="MedicEYE Server - TanJo Labs")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/incidents", StaticFiles(directory=str(INCIDENT_DIR)), name="incidents")
if (BASE_DIR / "static").exists():
    app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

cameras = {
    "cam1": CameraStream("cam1", CAM1_SOURCE),
    "cam2": CameraStream("cam2", CAM2_URL),
}
incident_mgr = IncidentManager()
ws_clients: List[WebSocket] = []
event_loop: Optional[asyncio.AbstractEventLoop] = None

runtime_stats = {
    "fps": 0.0,
    "latency_ms": 0.0,
    "active_detections": {"cam1": [], "cam2": []},
    "hailo_ready": False,
}


def broadcast_async(payload: dict):
    if event_loop is None or not ws_clients:
        return
    msg = json.dumps(payload)

    async def _send():
        dead = []
        for ws in list(ws_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in ws_clients:
                ws_clients.remove(ws)

    asyncio.run_coroutine_threadsafe(_send(), event_loop)


def draw_detections(frame: np.ndarray, detections: List[dict]) -> np.ndarray:
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        label = d["label"]
        conf = int(d["confidence"] * 100)
        color = (0, 140, 255) if label == "Wet Hazard" else (50, 50, 220)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        tag = f"{label} {conf}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(frame, tag, (x1 + 4, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


def inference_worker():
    print("[MedicEYE] Initializing Hailo-8L VDevice...")
    engine = HailoYOLOv8(HEF_PATH)
    runtime_stats["hailo_ready"] = True
    print("[MedicEYE] Hailo-8L Ready! Starting low-latency inference.")

    with engine.network_group.activate(engine.network_group_params):
        with InferVStreams(
            engine.network_group,
            engine.input_vstreams_params,
            engine.output_vstreams_params,
        ) as infer_pipeline:
            while True:
                ran_any = False
                for cam_id, cam in cameras.items():
                    if not cam.online or cam.frozen:
                        continue
                    frame = cam.get_frame()
                    if frame is None:
                        continue
                    ran_any = True

                    t0 = time.perf_counter()
                    orig_h, orig_w = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    inp, scale, pad_x, pad_y = engine.letterbox(rgb, 640)
                    raw_out = infer_pipeline.infer({engine.input_name: np.expand_dims(inp, axis=0)})
                    detections = engine.decode(raw_out, orig_w, orig_h, scale, pad_x, pad_y)
                    dt_ms = (time.perf_counter() - t0) * 1000.0

                    runtime_stats["latency_ms"] = round(dt_ms, 1)
                    runtime_stats["fps"] = round(1000.0 / max(dt_ms, 1.0), 1)
                    runtime_stats["active_detections"][cam_id] = detections

                    annotated = draw_detections(frame, detections)
                    ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                    if ok:
                        cam.set_annotated(annotated, jpg.tobytes())

                    if detections:
                        new_inc = incident_mgr.maybe_record(cam_id, annotated, detections)
                        if new_inc:
                            broadcast_async({"type": "new_incident", "incident": new_inc})

                if not ran_any:
                    time.sleep(0.03)


@app.on_event("startup")
async def on_startup():
    global event_loop
    event_loop = asyncio.get_running_loop()
    for cam in cameras.values():
        cam.start()
    threading.Thread(target=inference_worker, daemon=True).start()


# ==========================================
# API ROUTES
# ==========================================
class LoginReq(BaseModel):
    username: str
    password: str


class StatusUpdateReq(BaseModel):
    status: str
    actor: str = "Staff"


class Cam2ConfigReq(BaseModel):
    url: str


@app.get("/")
async def index():
    html_path = BASE_DIR / "templates" / "mediceye_dashboard.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return HTMLResponse("<h2>MedicEYE Server Running</h2>")


@app.post("/api/login")
async def login(req: LoginReq):
    user = USERS.get(req.username.strip().lower())
    if not user or user["password"] != req.password:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"ok": True, "role": user["role"], "name": user["name"], "token": uuid.uuid4().hex}


@app.get("/api/status")
async def get_status():
    return {
        "hailo_ready": runtime_stats["hailo_ready"],
        "fps": runtime_stats["fps"],
        "latency_ms": runtime_stats["latency_ms"],
        "storage_path": str(INCIDENT_DIR),
        "cameras": {
            cid: {
                **CAMERA_META[cid],
                "online": cam.online,
                "frozen": cam.frozen,
                "detections": runtime_stats["active_detections"][cid],
            }
            for cid, cam in cameras.items()
        },
    }


@app.post("/api/camera/{cam_id}/freeze")
async def toggle_freeze(cam_id: str):
    if cam_id not in cameras:
        raise HTTPException(status_code=404, detail="Unknown camera")
    cam = cameras[cam_id]
    cam.frozen = not cam.frozen
    return {"ok": True, "cam_id": cam_id, "frozen": cam.frozen}


@app.post("/api/camera/{cam_id}/snapshot")
async def manual_snapshot(cam_id: str):
    if cam_id not in cameras:
        raise HTTPException(status_code=404, detail="Unknown camera")
    cam = cameras[cam_id]
    with cam.lock:
        frame = cam.annotated_frame if cam.annotated_frame is not None else cam.frame
    if frame is None:
        raise HTTPException(status_code=400, detail="Camera has no frame yet")
    fname = f"SNAP-{datetime.now().strftime('%H%M%S')}_{cam_id}.jpg"
    cv2.imwrite(str(INCIDENT_DIR / fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return {"ok": True, "image_url": f"/incidents/{fname}", "filename": fname}


@app.get("/api/camera/{cam_id}/history")
async def get_camera_history(cam_id: str):
    if cam_id not in cameras:
        raise HTTPException(status_code=404, detail="Unknown camera")
    cam = cameras[cam_id]
    with cam.lock:
        timestamps = [ts for ts, _ in cam.history]
    return {"cam_id": cam_id, "count": len(timestamps), "timestamps": timestamps}


@app.get("/api/camera/{cam_id}/history/{idx}")
async def get_camera_history_frame(cam_id: str, idx: int):
    if cam_id not in cameras:
        raise HTTPException(status_code=404, detail="Unknown camera")
    cam = cameras[cam_id]
    with cam.lock:
        if idx < 0 or idx >= len(cam.history):
            raise HTTPException(status_code=404, detail="Frame index out of range")
        _, jpg = cam.history[idx]
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/incidents")
async def list_incidents():
    return {"incidents": incident_mgr.incidents}


@app.post("/api/incidents/{inc_id}/status")
async def update_incident(inc_id: str, req: StatusUpdateReq):
    updated = incident_mgr.update_status(inc_id, req.status.upper(), req.actor)
    if not updated:
        raise HTTPException(status_code=404, detail="Incident not found")
    broadcast_async({"type": "incident_updated", "incident": updated})
    return {"ok": True, "incident": updated}


@app.post("/api/config/cam2")
async def set_cam2_url(req: Cam2ConfigReq):
    cameras["cam2"].update_source(req.url)
    return {"ok": True, "cam2_url": req.url}


@app.get("/video_feed/{cam_id}")
async def video_feed(cam_id: str):
    if cam_id not in cameras:
        raise HTTPException(status_code=404, detail="Unknown camera")
    cam = cameras[cam_id]

    async def gen():
        last_seq = -1
        while True:
            if cam.annotated_jpeg is not None and (cam.frame_seq != last_seq or cam.frozen):
                last_seq = cam.frame_seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + cam.annotated_jpeg + b"\r\n"
                if cam.frozen:
                    await asyncio.sleep(0.25)
                else:
                    await asyncio.sleep(0.01)
            else:
                await asyncio.sleep(0.015)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        if ws in ws_clients:
            ws_clients.remove(ws)


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("MEDICEYE_HOST", "0.0.0.0")
    port = int(os.environ.get("MEDICEYE_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)