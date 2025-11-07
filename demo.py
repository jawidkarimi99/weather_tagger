"""
demo.py

Test script for the Weather Tagger module.

This script:
- Looks for images inside the 'sample_images/' folder.
- Calls tag_image() from tagger.py for each one.
- Prints the resulting weather and object tags.
"""

from pathlib import Path
from tagger import tag_image


def main():
    print("🔹 demo.py starting...")

    sample_dir = Path("sample_images")
    print("🔹 Looking in folder:", sample_dir.resolve())

    # Find all .jpg and .png images
    image_paths = list(sample_dir.glob("*.jpg")) + \
        list(sample_dir.glob("*.png"))
    print(f"🔹 Found {len(image_paths)} image(s):",
          [p.name for p in image_paths])

    if not image_paths:
        print("❌ No images found in sample_images/.")
        print("   ➜ Add some .jpg or .png files there and run this script again.")
        return

    for path in image_paths:
        try:
            print(f"\n➡ Processing {path.name} ...")
            tags = tag_image(str(path))
            weather = tags.get("weather_tags", [])
            objects = tags.get("object_tags", [])
            raw = tags.get("raw", {})
            print(
                f"✅ {path.name} -> weather={weather}, objects={objects}, raw={raw}")
        except Exception as e:
            print(f"❌ Error processing {path.name}: {e}")

    print("\n🏁 Done! All images processed.")


if __name__ == "__main__":
    print("🔹 __main__ block reached")
    main()
