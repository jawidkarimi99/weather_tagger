# Weather Tagger

This project is part of  **Weather Recognition System **.

The goal of this repository is to develop an **efficient tagging function** that:

- takes an input image (from a weather camera), and
- outputs **tags** that describe the **weather conditions** and optionally **objects** in the scene.

Later, this core function will be integrated into the company’s existing pipeline
(FTP server + Python scripts + database), but for now the focus is **just the tagging logic**.

---

## Project Structure

```text
weather_tagger/
├── tagger.py          # core tagging logic (tag_image)
├── demo.py            # script to test tag_image() on sample images
├── requirements.txt   # Python dependencies
├── .gitignore
├── models/            # (future) model weight files
└── sample_images/     # test images
```
Run the project in terminal using: "python demo.py"
