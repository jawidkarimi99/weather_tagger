"""
demo.py
-------
Runs the weather + object tagging pipeline on sample images.
Logs results with timing into inference_log.csv
"""

from pathlib import Path
import csv
import time
from tagger import tag_image


def main():
    print("\n🔹 demo.py starting with timing and logging...")

    sample_dir = Path("sample_images")
    image_paths = list(sample_dir.glob("*.jpg")) + \
        list(sample_dir.glob("*.png"))

    if not image_paths:
        print("❌ No images found in sample_images/. Add .jpg or .png files and rerun.")
        return

    log_path = Path("inference_log.csv")
    with open(log_path, "w", newline="") as csvfile:
        fieldnames = [
            "filename",
            "mode",
            "weather_tags",
            "object_tags",
            "confidence",
            "inference_time_sec",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for img_path in image_paths:
            start = time.time()
            try:
                result = tag_image(str(img_path), mode="ml")
                elapsed = round(time.time() - start, 3)

                weather = result.get("weather_tags", [])
                objects = result.get("object_tags", [])
                conf = result["raw"].get("confidence", 0.0)

                print(
                    f"✅ {img_path.name}: {weather} ({conf*100:.1f}%), "
                    f"objects={objects}, time={elapsed}s"
                )

                writer.writerow({
                    "filename": img_path.name,
                    "mode": "ml",
                    "weather_tags": ", ".join(weather),
                    "object_tags": ", ".join(objects),
                    "confidence": conf,
                    "inference_time_sec": elapsed,
                })

            except Exception as e:
                print(f"❌ Error processing {img_path.name}: {e}")

    print(f"\n🏁 Done! Logged results saved to {log_path.resolve()}")


if __name__ == "__main__":
    main()
