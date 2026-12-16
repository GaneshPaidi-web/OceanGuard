import os, json, time
from pathlib import Path
from collections import defaultdict
import numpy as np, cv2, torch, torch.nn as nn, torchvision
import supervision as sv

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
NF = 10
DEFAULT_RULES = dict(disp_ref=2.0, motion_ref=0.06, min_gap=2,
                     w_still=0.4, w_struggle=0.3, w_gaps=0.3, w_vertical=0.0)   # untuned guesses

def is_person_name(n):
    n = n.lower()
    return any(k in n for k in ("swimmer", "floater", "person", "head", "people")) and "boat" not in n

# ---------------------------------------------------------------- detector (tiled)
class TiledDetector:
    def __init__(self, model_dir, tile=1024, overlap=0.2, conf=0.25, nms_iou=0.5, device=None, batch=8):
        from transformers import AutoImageProcessor, DFineForObjectDetection
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.model = DFineForObjectDetection.from_pretrained(model_dir).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.person_ids = [i for i, n in self.id2label.items() if is_person_name(n)]
        self.tile, self.overlap, self.conf, self.nms_iou, self.batch = tile, overlap, conf, nms_iou, batch

    @torch.no_grad()
    def __call__(self, frame_bgr, conf=None):
        conf = self.conf if conf is None else conf
        H, W = frame_bgr.shape[:2]; rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
        c = min(self.tile, W, H); st = max(1, int(c * (1 - self.overlap)))
        xs, ys = list(range(0, W - c + 1, st)), list(range(0, H - c + 1, st))
        if xs[-1] != W - c: xs.append(W - c)
        if ys[-1] != H - c: ys.append(H - c)
        wins = [(x, y) for y in ys for x in xs]; B, S, L = [], [], []
        for i in range(0, len(wins), self.batch):
            ch = wins[i:i + self.batch]
            inp = self.processor(images=[rgb[y:y + c, x:x + c] for x, y in ch], return_tensors="pt").to(self.device)
            res = self.processor.post_process_object_detection(
                self.model(pixel_values=inp["pixel_values"]), threshold=conf, target_sizes=[(c, c)] * len(ch))
            for (x, y), r in zip(ch, res):
                b = r["boxes"].cpu().numpy().copy(); b[:, [0, 2]] += x; b[:, [1, 3]] += y
                B.append(b); S.append(r["scores"].cpu().numpy()); L.append(r["labels"].cpu().numpy())
        B, S, L = np.concatenate(B), np.concatenate(S), np.concatenate(L)
        if len(B) == 0: return sv.Detections.empty()
        keep = torchvision.ops.batched_nms(torch.tensor(B), torch.tensor(S), torch.tensor(L), self.nms_iou).numpy()
        return sv.Detections(xyxy=B[keep], confidence=S[keep], class_id=L[keep].astype(int))

# ---------------------------------------------------------------- frames
def iter_frames(src, target_fps=5, src_fps=30, start=0, end=None):
    """src: video file, URL/RTSP, camera index, or folder of frames."""
    if isinstance(src, str) and os.path.isdir(src):
        files = sorted(p for p in Path(src).iterdir() if p.suffix.lower() in IMG_EXT)
        step = max(1, round(src_fps / target_fps)); k = 0
        for i, p in enumerate(files):
            t = i / src_fps
            if t < start or (end and t > end): continue
            if i % step == 0: yield k, cv2.imread(str(p)); k += 1
        return
    cap = cv2.VideoCapture(src); assert cap.isOpened(), f"cannot open {src}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30; step = max(1, round(fps / target_fps))
    if start: cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    i = k = 0
    while True:
        if not cap.grab(): break
        if end and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 > end: break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok: break
            yield k, fr; k += 1
        i += 1
    cap.release()

def inter_frac(b, others):
    if len(others) == 0: return 0.0
    x1, y1 = np.maximum(b[0], others[:, 0]), np.maximum(b[1], others[:, 1])
    x2, y2 = np.minimum(b[2], others[:, 2]), np.minimum(b[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return float((inter / ((b[2] - b[0]) * (b[3] - b[1]) + 1e-6)).max())

# ---------------------------------------------------------------- features
def window_features(fr, s, win):
    """(win, NF) scale-invariant features for one track over frames [s, s+win), or None.
    cols: x, y (relative to window start, in body sizes), w, h, aspect h/w, vx, vy, motion, near_object, visible"""
    ks = [t for t in range(s, s + win) if t in fr]
    if len(ks) < 0.3 * win: return None
    size = np.median([max(fr[t]["w"], fr[t]["h"]) for t in ks]) + 1e-6
    ox, oy = fr[ks[0]]["cx"], fr[ks[0]]["cy"]
    arr = np.zeros((win, NF), np.float32); prev = None
    for i, t in enumerate(range(s, s + win)):
        d = fr.get(t)
        if d is None: continue
        vx = vy = 0.0
        if prev is not None: vx, vy = (d["cx"] - prev["cx"]) / size, (d["cy"] - prev["cy"]) / size
        arr[i] = [(d["cx"] - ox) / size, (d["cy"] - oy) / size, d["w"] / size, d["h"] / size,
                  min(d["h"] / max(d["w"], 1e-6), 5.0), vx, vy, d["motion"], d["near"], 1.0]
        prev = d
    return arr

def make_windows(tracks, n_frames, win, stride):
    X = []
    for fr in tracks.values():
        for s in range(0, max(1, n_frames - win + 1), stride):
            a = window_features(fr, s, win)
            if a is not None: X.append(a)
    return X

def rule_score(a, p=DEFAULT_RULES):
    """Risk 0..1: staying in place + struggling in place + repeated disappearing (+ optional upright posture)."""
    vis = a[:, 9] > 0; idx = np.where(vis)[0]
    if len(idx) < 3: return 0.0, {}
    disp = float(np.linalg.norm(a[idx[-1], :2] - a[idx[0], :2]))
    still = 1 - min(disp / p["disp_ref"], 1)
    struggle = min(float(a[vis, 7].mean()) / p["motion_ref"], 1) * still
    gaps = run = 0
    for m in (~vis[idx[0]:idx[-1] + 1]):
        if m: run += 1
        else: gaps += run >= p["min_gap"]; run = 0
    gapc = min(gaps / 2, 1)
    vertical = float(np.clip((np.median(a[vis, 4]) - 0.8) / 0.6, 0, 1))   # only meaningful for oblique cameras
    near = float(a[vis, 8].mean()) > 0.5                                   # beside a boat/buoy/gear: ignore
    w = (p["w_still"], p["w_struggle"], p["w_gaps"], p["w_vertical"])
    score = (w[0] * still + w[1] * struggle + w[2] * gapc + w[3] * vertical) / sum(w)
    return (0.0 if near else float(score)), dict(still=still, struggle=struggle, gaps=gaps, vertical=vertical, near=near)

# ---------------------------------------------------------------- learned model
class BehaviorGRU(nn.Module):
    def __init__(s, nf=NF, nc=4, hid=64):
        super().__init__()
        s.gru = nn.GRU(nf, hid, 2, batch_first=True, dropout=0.2, bidirectional=True)
        s.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid * 2, nc))
    def forward(s, x): o, _ = s.gru(x); return s.fc(o.mean(1))

def load_gru(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    net = BehaviorGRU(nc=len(ck["classes"])).to(device); net.load_state_dict(ck["state"]); net.eval()
    return dict(net=net, mu=np.asarray(ck["mu"], np.float32), sd=np.asarray(ck["sd"], np.float32),
                pos=ck["classes"].index("distress_drowning"), device=device)

def gru_prob(g, a):
    x = torch.tensor(((a - g["mu"]) / g["sd"])[None]).float().to(g["device"])
    with torch.no_grad(): return float(torch.softmax(g["net"](x), 1)[0, g["pos"]])

# ---------------------------------------------------------------- alert logic
class AlertLogic:
    """Fire when risk > thr for `persist` consecutive evaluations; re-arm once risk < thr*rearm."""
    def __init__(self, thr, persist, rearm=0.7):
        self.thr, self.persist, self.rearm = thr, persist, rearm
        self.streak, self.active = defaultdict(int), defaultdict(bool)
    def update(self, tid, r):
        self.streak[tid] = self.streak[tid] + 1 if r > self.thr else 0
        fired = False
        if self.streak[tid] >= self.persist and not self.active[tid]:
            self.active[tid] = True; fired = True
        if r < self.thr * self.rearm: self.active[tid] = False
        return fired

def alerts_from_trace(trace, thr, persist):
    lg, out = AlertLogic(thr, persist), []
    for t, tid, r in trace:
        if lg.update(tid, r): out.append((t, tid))
    return out

# ---------------------------------------------------------------- monitor
class DrowningMonitor:
    def __init__(self, detector, fps=5, win_seconds=6, eval_every=5, lost_seconds=6, thr=0.6, persist=4,
                 mode="rule", gru=None, camera="fixed", rule_params=None, keep_all=False, evaluate=True, conf=0.25):
        self.det, self.fps, self.win, self.eval_every = detector, fps, int(win_seconds * fps), eval_every
        self.thr, self.persist, self.lost_seconds = thr, persist, lost_seconds
        if mode in ("gru", "fused") and gru is None:
            print("WARNING: no GRU loaded, using rule mode"); mode = "rule"
        self.mode, self.gru, self.camera = mode, gru, camera
        self.rp = dict(DEFAULT_RULES, **(rule_params or {}))
        self.keep_all, self.evaluate, self.conf = keep_all, evaluate, conf
        self.reset()

    def reset(self):
        self.tracker = sv.ByteTrack(frame_rate=self.fps, lost_track_buffer=int(self.lost_seconds * 30))
        self.alert = AlertLogic(self.thr, self.persist)
        self.tracks, self.risk, self.trace = defaultdict(dict), defaultdict(float), []
        self.k, self.prev_gray, self.prev_small, self.gx, self.gy = 0, None, None, 0.0, 0.0

    def _shift(self, gray):   # rough global-motion estimate for moving cameras; a fixed camera is far better
        sm = cv2.resize(gray, (320, max(8, int(320 * gray.shape[0] / gray.shape[1]))))
        if self.prev_small is not None and self.prev_small.shape == sm.shape:
            (dx, dy), resp = cv2.phaseCorrelate(self.prev_small, sm, cv2.createHanningWindow(sm.shape[::-1], cv2.CV_32F))
            if resp > 0.05:
                self.gx += dx * gray.shape[1] / sm.shape[1]; self.gy += dy * gray.shape[0] / sm.shape[0]
        self.prev_small = sm

    def _risk(self, a):
        rr = rule_score(a, self.rp)[0] if self.mode in ("rule", "fused") else 0.0
        gg = gru_prob(self.gru, a) if self.mode in ("gru", "fused") else 0.0
        return rr if self.mode == "rule" else gg if self.mode == "gru" else 0.5 * (rr + gg)

    def step(self, frame, t=None):
        k = self.k; self.k += 1; t = k / self.fps if t is None else t
        H, W = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.camera == "moving": self._shift(gray)
        det = self.det(frame, self.conf)
        isp = np.isin(det.class_id, self.det.person_ids)
        others, people = det[~isp], det[isp]
        people = self.tracker.update_with_detections(people)
        ids = [int(i) for i in people.tracker_id] if people.tracker_id is not None else []
        for xyxy, tid in zip(people.xyxy, ids):
            x1, y1, x2, y2 = np.clip(xyxy, 0, [W, H, W, H]).astype(int)
            if x2 - x1 < 2 or y2 - y1 < 2: continue
            motion = 0.0
            if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                motion = float(np.abs(gray[y1:y2, x1:x2] - self.prev_gray[y1:y2, x1:x2]).mean() / 255)
            self.tracks[tid][k] = dict(cx=(x1 + x2) / 2 - self.gx, cy=(y1 + y2) / 2 - self.gy,
                                       w=float(x2 - x1), h=float(y2 - y1), motion=motion,
                                       near=float(inter_frac(xyxy, others.xyxy) > 0.3))
        self.prev_gray = gray
        new = []
        if self.evaluate and k >= self.win - 1 and k % self.eval_every == 0:
            boxes = dict(zip(ids, people.xyxy))
            for tid in ids:
                a = window_features(self.tracks[tid], k - self.win + 1, self.win)
                if a is None: continue
                r = self._risk(a); self.risk[tid] = r; self.trace.append((t, tid, r))
                if self.alert.update(tid, r):
                    new.append(dict(track=tid, t=float(t), risk=float(r), box=[float(v) for v in boxes[tid]]))
        if not self.keep_all and k % 50 == 0:     # bound memory in long live runs
            for tid in list(self.tracks):
                self.tracks[tid] = {f: d for f, d in self.tracks[tid].items() if f >= k - 3 * self.win}
                if not self.tracks[tid]: del self.tracks[tid]
        return dict(k=k, t=t, people=people, ids=ids, risk=self.risk, thr=self.thr, alerts=new,
                    active={i for i, v in self.alert.active.items() if v})

# ---------------------------------------------------------------- output
def draw(frame, out, max_w=1920):
    sc = min(1.0, max_w / frame.shape[1])
    vis = cv2.resize(frame, None, fx=sc, fy=sc) if sc < 1 else frame.copy()
    for box, tid in zip(out["people"].xyxy, out["ids"]):
        r = out["risk"].get(tid, 0.0)
        col = (0, 0, 255) if tid in out["active"] else ((0, 165, 255) if r > out["thr"] else (0, 200, 0))
        x1, y1, x2, y2 = (box * sc).astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(vis, f"#{tid} {r:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.putText(vis, f"t={out['t']:.0f}s" + ("  ALERT" if out["active"] else ""), (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if out["active"] else (255, 255, 255), 2)
    return vis

class AlertSink:
    """Saves a snapshot + JSON line per alert; optionally POSTs to a webhook."""
    def __init__(self, out_dir="alerts", webhook=None):
        self.dir = Path(out_dir); self.dir.mkdir(parents=True, exist_ok=True); self.webhook = webhook
    def __call__(self, ev, frame):
        ts = time.strftime("%Y%m%d_%H%M%S"); img = frame.copy()
        x1, y1, x2, y2 = map(int, ev["box"]); cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        path = self.dir / f"{ts}_track{ev['track']}.jpg"; cv2.imwrite(str(path), img)
        rec = dict(ev, time=ts, snapshot=str(path))
        with open(self.dir / "alerts.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
        if self.webhook:
            try:
                import requests; requests.post(self.webhook, json=rec, timeout=3)
            except Exception as e: print("webhook failed:", e)

def run(src, mon, out_path=None, start=0, end=None, sink=None, src_fps=30, max_w=1920, verbose=True):
    mon.reset(); writer, alerts, n = None, [], 0
    for k, frame in iter_frames(src, mon.fps, src_fps, start, end):
        out = mon.step(frame, start + k / mon.fps); n += 1
        for ev in out["alerts"]:
            alerts.append(ev)
            if verbose: print(f"ALERT track #{ev['track']} t={ev['t']:.1f}s risk={ev['risk']:.2f}")
            if sink: sink(ev, frame)
        if out_path:
            vis = draw(frame, out, max_w)
            if writer is None:
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), mon.fps, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
    if writer: writer.release()
    return dict(alerts=alerts, seconds=n / mon.fps, frames=n)
