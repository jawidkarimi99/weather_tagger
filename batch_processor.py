"""
batch_processor.py
------------------
Phase 4 — Integration & Automation
Scans the input folder for new images, runs tag_image(),
logs results, and moves processed files automatically.
"""

import os
import time
import csv
import shutil
import json
from pathlib import Path
from tagger import tag_image


def load_config():
    with open("config.json") as f:
        return json.load(f)


def process_batch():
    cfg = load_config()
    inp = Path(cfg["input_folder"])
    proc = Path(cfg["processed_folder"])
    log_path = Path(cfg["log_file"])
    mode = cfg["mode"]

    proc.mkdir(exist_ok=True)
    log_path.parent.mkdir(exist_ok=True)

    images = [p for p in inp.glob("*.jpg")] + [p for p in inp.glob("*.png")]
    if not images:
        print("No new images found.")
        return

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["filename", "weather", "objects",
                            "confidence", "time_sec"])

        for img in images:
            start = time.time()
            try:
                res = tag_image(str(img), mode=mode)
                elapsed = round(time.time() - start, 3)

                w = ", ".join(res["weather_tags"])
                o = ", ".join(res["object_tags"])
                c = res["raw"].get("confidence", "-")

                print(
                    f"✅ {img.name}: {w} | {o} ({c*100 if isinstance(c, float) else c}%) in {elapsed}s")
                writer.writerow([img.name, w, o, c, elapsed])

                # Move processed file
                shutil.move(img, proc / img.name)

            except Exception as e:
                print(f"❌ Error processing {img.name}: {e}")


if __name__ == "__main__":
    cfg = load_config()
    interval = cfg.get("interval_sec", 60)

    print(f"🔁 Starting automated batch processor (every {interval}s)...\n")
    while True:
        process_batch()
        print("🕐 Waiting for next cycle...\n")
        time.sleep(interval)
