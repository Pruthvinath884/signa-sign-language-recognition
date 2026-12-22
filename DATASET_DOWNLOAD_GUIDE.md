# Signa – Automated Dataset Download & Organization Guide (Phase 2)

This guide covers automated, resumable downloading and license verification using `backend/dataset_downloader.py`.

---

## 1. Structured `data/` Directory Layout

```text
data/
  raw/
    include50_rtislt/      # INCLUDE-50 958 MediaPipe Holistic sequences (MIT / CC BY 4.0)
    realsign62/            # RealSign62 23,400 ISL alphabet images across 4 signers (CC0-1.0)
    ayesha_isl_alpha/      # Ayesha 12,700 alphabet images (Apache-2.0, variant-audited)
    include_zenodo_videos/ # Optional full raw category ZIPs from Zenodo 4010759 (CC BY 4.0)
  processed/
    videos/                # Signa webcam clips & processed video manifests
    landmarks/             # Verified static & dynamic landmark feature caches (.npz/.npy)
    sequences/             # Leakage-safe train/val/test tensor splits
  metadata/
    dataset_manifest.json  # Download timestamps, checksums, archive sizes
    label_mapping.json     # Unified dynamic & static class label mappings
    source_licenses.json   # Explicit SPDX licenses, commercial status & attributions
    vocabulary_inventory.json
```

---

## 2. Exact Commands to Execute Downloads

```powershell
# Activate Python environment
venv\Scripts\activate

# 1. Inspect all cataloged sources & access rules
python -m backend.dataset_downloader list

# 2. Automatically download, verify hashes, and extract primary open datasets:
#    - include50_rtislt (50 dynamic ISL word classes, 958 clips)
#    - ayesha_isl_alpha (26 static alphabet classes, 120.7 MB)
#    - realsign62       (26 fingerspelled ISL A-Z classes, 4 signers, 656.7 MB)
python -m backend.dataset_downloader download --sources include50_rtislt ayesha_isl_alpha realsign62

# 3. (Optional) Download full HD video category archives from Zenodo Record 4010759 (CC BY 4.0):
python -m backend.dataset_downloader download-include-category --files Greetings_2of2.zip Seasons_1of1.zip
```

Resumable downloads automatically recover `.part` / `.parts/` transfers if interrupted, validate ZIP member integrity via `zipfile.ZipFile.testzip()`, verify SHA-256 / MD5 hashes, and skip already-verified downloads cleanly.
