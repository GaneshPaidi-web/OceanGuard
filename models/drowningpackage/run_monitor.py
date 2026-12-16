import argparse, json
from pathlib import Path
import drown_core as dc
ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True); ap.add_argument("--model", default="dfine_swimmer")
ap.add_argument("--gru", default="behavior/behavior_gru.pt"); ap.add_argument("--config", default="config.json")
ap.add_argument("--out", default=None); ap.add_argument("--alerts", default="alerts"); ap.add_argument("--webhook", default=None)
a = ap.parse_args(); cfg = json.load(open(a.config))
det = dc.TiledDetector(a.model, tile=cfg["tile"], conf=cfg["conf"])
gru = dc.load_gru(a.gru) if cfg["mode"] != "rule" and Path(a.gru).exists() else None
mon = dc.DrowningMonitor(det, fps=cfg["fps"], win_seconds=cfg["win_seconds"], eval_every=cfg["eval_every"],
                         thr=cfg["thr"], persist=cfg["persist"], mode=cfg["mode"], gru=gru,
                         camera=cfg["camera"], rule_params=cfg["rule_params"])
src = int(a.source) if a.source.isdigit() else a.source
print(dc.run(src, mon, out_path=a.out, sink=dc.AlertSink(a.alerts, a.webhook)))
