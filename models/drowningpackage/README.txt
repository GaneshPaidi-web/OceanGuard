Beach drowning alert system
Run:  pip install -r requirements.txt
      python run_monitor.py --source <rtsp-url | video.mp4 | frame_folder | 0> [--out out.mp4] [--webhook URL]
Alerts are saved to ./alerts (snapshot + alerts.jsonl). Assistive tool for lifeguards, not a replacement.
Thresholds in config.json are untuned: calibrate on your own footage before relying on them.
