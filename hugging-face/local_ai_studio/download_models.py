"""Download every local model once, so the app can run with no internet.

Run:  python3 download_models.py
Models are saved in ~/.cache/huggingface/hub (about 15 GB in total).
Running it again only downloads what is missing.
"""

from huggingface_hub import snapshot_download

from models import CATALOG

for key, m in CATALOG.items():
    if m["provider"] != "local":
        continue
    print(f"\n=== {m['label']}  ({m['repo']}, ~{m['size_gb']} GB) ===")
    snapshot_download(m["repo"], allow_patterns=m.get("files"))
print("\nAll models downloaded. You can now run the app offline: python3 app.py")
