"""
Automated, Resumable & License-Verified ISL Dataset Acquisition System (Phase 2).

Downloads only explicitly permitted open datasets cleanly into `data/raw/<source_id>/`,
verifies file integrity (size, ZIP validation, SHA-256/MD5 checksums, corruption checks),
prevents duplicate downloads/samples, and writes structured manifests under `data/metadata/`.

Strictly skips gated, institutional-request, or non-commercial/restricted sources while
recording clear manual application instructions in `data/metadata/dataset_manifest.json`.

CLI usage:
    python -m backend.dataset_downloader list
    python -m backend.dataset_downloader download --sources realsign62 ayesha_isl_alpha include50_rtislt
    python -m backend.dataset_downloader download-include-category --files Greetings_2of2.zip
"""

import argparse
import concurrent.futures
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import shutil
import ssl
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import zipfile

import requests

from backend.config import BASE_DIR

DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_METADATA_DIR = DATA_DIR / "metadata"

DOWNLOAD_TIMEOUT = 45
SSL_CTX = ssl.create_default_context()

# Verified open & restricted online ISL sources cataloged in Phase 1
ONLINE_DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "realsign62": {
        "name": "RealSign62 Fingerspelled ISL Alphabets",
        "source_url": "https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset",
        "download_url": "https://media.githubusercontent.com/media/RealSign62/RealSign-Indian-Sign-Language-Dataset/main/Dataset.zip",
        "license_spdx": "CC0-1.0",
        "commercial_ok": True,
        "download_allowed": True,
        "expected_bytes": 656689688,
        "sha256": "008cae248e346b8c31fbbea057fcc3f69c6909d29a88e6bb1fb0369f528de2b5",
        "modality": "static_images",
        "classes": 26,
        "signers": 4,
        "archive_name": "Dataset.zip",
        "raw_subdir": "realsign62",
        "attribution": "RealSign62 Public Domain ISL Alphabet Database (CC0-1.0).",
    },
    "ayesha_isl_alpha": {
        "name": "Indian Sign Language Alphabet Image Dataset (ayesha-hannure)",
        "source_url": "https://github.com/ayesha-hannure/Indian-Sign-Language-dataset",
        "download_url": "https://media.githubusercontent.com/media/ayesha-hannure/Indian-Sign-Language-dataset/main/dataset_ISL.zip",
        "license_spdx": "Apache-2.0",
        "commercial_ok": True,
        "download_allowed": True,
        "expected_bytes": 120701659,
        "sha256": "b6e253c70ee65d6cbd3805e6ed2a0656673bbf3e0684c6e9ea2011f3caa6fb78",
        "modality": "static_images",
        "classes": 26,
        "signers": None,
        "archive_name": "dataset_ISL.zip",
        "raw_subdir": "ayesha_isl_alpha",
        "attribution": "ayesha-hannure/Indian-Sign-Language-dataset (Apache-2.0).",
    },
    "include50_rtislt": {
        "name": "INCLUDE-50 Pre-Extracted Holistic Landmark Sequences (RTISLT / AI4Bharat)",
        "source_url": "https://github.com/Danshivam/RTISLT",
        "download_url": "https://codeload.github.com/Danshivam/RTISLT/zip/refs/heads/main",
        "license_spdx": "MIT + CC-BY-4.0 (INCLUDE-50)",
        "commercial_ok": True,
        "download_allowed": True,
        "expected_bytes": None,
        "sha256": None,
        "modality": "dynamic_landmarks_npy",
        "classes": 50,
        "signers": "Natural INCLUDE deaf signers",
        "archive_name": "RTISLT-main.zip",
        "raw_subdir": "include50_rtislt",
        "attribution": "INCLUDE (Sridhar et al., AI4Bharat, CC BY 4.0) + Danshivam/RTISLT MediaPipe Holistic extraction (MIT).",
    },
    "include_hf_ccby": {
        "name": "INCLUDE Extra Daily Words Video Subset (CC BY 4.0 via HuggingFace)",
        "source_url": "https://huggingface.co/datasets/Angirekula/isl-isolated-40words",
        "license_spdx": "CC-BY-4.0",
        "commercial_ok": True,
        "download_allowed": True,
        "modality": "dynamic_videos",
        "classes": 5,
        "raw_subdir": "include_hf_ccby",
        "attribution": "Sridhar et al., INCLUDE (AI4Bharat, CC BY 4.0); strictly verified INCLUDE subset only (FRIEND, HOSPITAL, MARKET, OKAY, SCHOOL).",
    },
    "include_zenodo_full": {
        "name": "INCLUDE Raw Video Dataset (Zenodo Record 4010759)",
        "source_url": "https://zenodo.org/record/4010759",
        "api_url": "https://zenodo.org/api/records/4010759",
        "license_spdx": "CC-BY-4.0",
        "commercial_ok": True,
        "download_allowed": True,
        "modality": "dynamic_videos",
        "classes": 263,
        "raw_subdir": "include_zenodo_videos",
        "attribution": "Sridhar et al., 'INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition', ACM MM 2020 (CC BY 4.0).",
    },
    "fdmse_isl": {
        "name": "FDMSE-ISL Multi-View Dataset",
        "source_url": "https://cs.rkmvu.ac.in/~isl/isl-dataset/",
        "license_spdx": "Institutional Research Only",
        "commercial_ok": False,
        "download_allowed": False,
        "manual_instructions": "Submit institutional request form at https://cs.rkmvu.ac.in/~isl/isl-dataset/ and await credentials from RKMVERI ARGISL.",
    },
    "mendeley_islvt": {
        "name": "ISLVT Sentence Video & Gloss Dataset (Mendeley 98mzk82wbb)",
        "source_url": "https://data.mendeley.com/datasets/98mzk82wbb/1",
        "license_spdx": "CC-BY-4.0",
        "commercial_ok": True,
        "download_allowed": False,
        "manual_instructions": "Mendeley CDN rejects non-browser downloads (HTTP 403). Open https://data.mendeley.com/datasets/98mzk82wbb/1 in a browser, click Download All, and extract into data/raw/mendeley_islvt/.",
    },
    "mendeley_islan": {
        "name": "ISLAN Alphanumeric Dataset (Mendeley rc349j45m5/1)",
        "source_url": "https://data.mendeley.com/datasets/rc349j45m5/1",
        "license_spdx": "CC-BY-4.0",
        "commercial_ok": True,
        "download_allowed": False,
        "manual_instructions": "Open https://data.mendeley.com/datasets/rc349j45m5/1 in a browser to download and place files into data/raw/mendeley_islan/.",
    },
    "iiita_robita": {
        "name": "IIITA-ROBITA ISL Database",
        "source_url": "https://robita.iiita.ac.in/dataset.php",
        "license_spdx": "Academic Non-Commercial Only",
        "commercial_ok": False,
        "download_allowed": False,
        "manual_instructions": "Host unreachable (DNS Errno 11001) and restricted to academic research.",
    },
    "islrtc_dictionary": {
        "name": "Government of India ISLRTC Dictionary",
        "source_url": "https://divyangjan.depwd.gov.in/islrtc/",
        "license_spdx": "Government Copyright (Reference Only)",
        "commercial_ok": False,
        "download_allowed": False,
        "manual_instructions": "Do not scrape dictionary videos; view online strictly for human sign reference.",
    },
    "huggingface_cislr": {
        "name": "Exploration-Lab/CISLR",
        "source_url": "https://huggingface.co/datasets/Exploration-Lab/CISLR",
        "license_spdx": "AFL-3.0",
        "commercial_ok": True,
        "download_allowed": False,
        "manual_instructions": "Gated Hugging Face dataset; requires manual HF login and acceptance on dataset card before huggingface_hub download.",
    },
}


def ensure_data_layout() -> None:
    """Create canonical data/{raw,processed,metadata} directory tree."""
    for d in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR / "videos",
        DATA_PROCESSED_DIR / "landmarks",
        DATA_PROCESSED_DIR / "sequences",
        DATA_METADATA_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def compute_file_digest(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_bytes: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    expected_md5: Optional[str] = None,
    parallel_streams: int = 4,
) -> Path:
    """
    Download a file cleanly with HTTP Range resume or multi-chunk range fetching,
    returning immediately if verified checksum/size already exists locally.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Idempotency check
    if dest_path.exists():
        if expected_sha256 and compute_file_digest(dest_path, "sha256").lower() == expected_sha256.lower():
            return dest_path
        if expected_md5 and compute_file_digest(dest_path, "md5").lower() == expected_md5.lower():
            return dest_path
        if expected_bytes is not None and dest_path.stat().st_size == expected_bytes:
            return dest_path
        if expected_bytes is None and expected_sha256 is None and expected_md5 is None and dest_path.stat().st_size > 1024:
            return dest_path

    # 2. If exact byte size known & >= 20 MB, try multi-stream Range chunks into part directory
    if expected_bytes is not None and expected_bytes >= 20 * 1024 * 1024 and parallel_streams > 1:
        part_dir = dest_path.with_suffix(dest_path.suffix + ".parts")
        part_dir.mkdir(parents=True, exist_ok=True)
        chunk_size = 8 * 1024 * 1024  # 8 MB ranges for fast clean resume
        ranges = []
        offset = 0
        idx = 0
        while offset < expected_bytes:
            end = min(expected_bytes - 1, offset + chunk_size - 1)
            ranges.append((idx, offset, end))
            offset = end + 1
            idx += 1

        def _fetch_part(item: tuple[int, int, int]) -> None:
            p_idx, start_b, end_b = item
            p_file = part_dir / f"part_{p_idx:04d}.bin"
            need_len = end_b - start_b + 1
            if p_file.exists() and p_file.stat().st_size == need_len:
                return
            for attempt in range(6):
                try:
                    req = urllib.request.Request(
                        url,
                        headers={
                            "User-Agent": "Signa-Dataset-Downloader/1.0",
                            "Range": f"bytes={start_b}-{end_b}",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT, context=SSL_CTX) as resp:
                        data = resp.read()
                    if len(data) == need_len:
                        tmp_p = p_file.with_suffix(".tmp")
                        tmp_p.write_bytes(data)
                        tmp_p.replace(p_file)
                        return
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(min(10.0, 1.5 * (attempt + 1)))

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_streams) as pool:
                list(pool.map(_fetch_part, ranges))

            tmp_out = dest_path.with_suffix(dest_path.suffix + ".part")
            with tmp_out.open("wb") as out_f:
                for p_idx, _, _ in ranges:
                    out_f.write((part_dir / f"part_{p_idx:04d}.bin").read_bytes())
            tmp_out.replace(dest_path)
            shutil.rmtree(part_dir, ignore_errors=True)
        except Exception:
            # Fall back to single-stream resumable download below cleanly
            pass

    if not dest_path.exists():
        part_file = dest_path.with_suffix(dest_path.suffix + ".part")
        for resume_try in range(12):
            existing = part_file.stat().st_size if part_file.exists() else 0
            if expected_bytes is not None and existing >= expected_bytes:
                break
            headers = {"User-Agent": "Signa-Dataset-Downloader/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT, context=SSL_CTX) as resp:
                    mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
                    with part_file.open(mode) as f:
                        while True:
                            block = resp.read(256 * 1024)
                            if not block:
                                break
                            f.write(block)
                break
            except Exception:
                if resume_try == 11:
                    raise
                time.sleep(min(12.0, 2.0 * (resume_try + 1)))
        part_file.replace(dest_path)

    if expected_bytes is not None and dest_path.stat().st_size != expected_bytes:
        raise IOError(
            f"Size mismatch for {dest_path.name}: got {dest_path.stat().st_size}, expected {expected_bytes}."
        )
    if expected_sha256:
        actual = compute_file_digest(dest_path, "sha256").lower()
        if actual != expected_sha256.lower():
            raise IOError(f"SHA-256 mismatch for {dest_path.name}: got {actual}, expected {expected_sha256}")
    if expected_md5:
        actual_m = compute_file_digest(dest_path, "md5").lower()
        if actual_m != expected_md5.lower():
            raise IOError(f"MD5 mismatch for {dest_path.name}: got {actual_m}, expected {expected_md5}")

    return dest_path


def extract_and_verify_zip(zip_path: Path, extract_dir: Path) -> Dict[str, Any]:
    """Validate ZIP integrity, extract cleanly if not already extracted, and count files."""
    marker = extract_dir / ".extracted_ok.json"
    if marker.exists():
        try:
            return json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            pass

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"Corrupted ZIP member '{bad}' inside {zip_path.name}")
        zf.extractall(extract_dir)
        members = len(zf.namelist())

    info = {
        "archive": zip_path.name,
        "extracted_at": datetime.now().isoformat(timespec="seconds"),
        "member_count": members,
        "integrity_verified": True,
    }
    marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def download_include_hf_ccby(
    words: Tuple[str, ...] = ("friend", "hospital", "market", "okay", "school"),
) -> Dict[str, Any]:
    """
    Download ONLY verified CC-BY-4.0 `INCLUDE` clips for additional everyday ISL words
    (`FRIEND`, `HOSPITAL`, `MARKET`, `OKAY`, `SCHOOL`) with strict SHA-256 verification.
    Never downloads non-commercial / academic-only sources (`ISL500`, etc.).
    """
    ensure_data_layout()
    out_dir = DATA_RAW_DIR / "include_hf_ccby"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_url = "https://huggingface.co/datasets/Angirekula/isl-isolated-40words/raw/main/metadata.csv"
    resp = requests.get(meta_url, timeout=25)
    resp.raise_for_status()

    target_set = {w.strip().lower() for w in words}
    rows = [
        r
        for r in csv.DictReader(io.StringIO(resp.text))
        if str(r.get("dataset", "")).strip().upper() == "INCLUDE"
        and str(r.get("word", "")).strip().lower() in target_set
    ]

    manifest_rows: List[Dict[str, str]] = []
    downloaded = 0
    reused = 0
    thread_local = __import__("threading").local()

    def _get_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            thread_local.session = sess
        return sess

    def _process_row(row: Dict[str, str]) -> Tuple[str, Dict[str, str]]:
        word_norm = str(row["word"]).strip().upper().replace(" ", "_")
        vpath = str(row["video_path"]).strip()
        sha_exp = str(row.get("sha256", "")).strip().lower()
        clip_name = Path(vpath).name
        dest = out_dir / word_norm / clip_name
        dest.parent.mkdir(parents=True, exist_ok=True)

        status_flag = "downloaded"
        if dest.exists() and (not sha_exp or compute_file_digest(dest, "sha256").lower() == sha_exp):
            status_flag = "reused"
        else:
            clip_url = f"https://huggingface.co/datasets/Angirekula/isl-isolated-40words/resolve/main/{vpath}"
            sess = _get_session()
            last_exc: Optional[Exception] = None
            for attempt in range(5):
                try:
                    r = sess.get(clip_url, timeout=60)
                    r.raise_for_status()
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    if sha_exp and compute_file_digest(tmp, "sha256").lower() != sha_exp:
                        tmp.unlink(missing_ok=True)
                        raise RuntimeError(f"SHA-256 mismatch downloading {clip_url}")
                    tmp.replace(dest)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    time.sleep(min(8.0, 1.2 * (attempt + 1)))
            if last_exc is not None:
                raise last_exc

        meta_entry = {
            "word": word_norm,
            "signer": str(row.get("signer", "")).strip(),
            "original_filename": str(row.get("original_filename", "")).strip(),
            "sha256": sha_exp,
            "local_path": str(dest.relative_to(out_dir)),
            "license": "CC-BY-4.0 (INCLUDE)",
        }
        return status_flag, meta_entry

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for flag, entry in pool.map(_process_row, rows):
            if flag == "reused":
                reused += 1
            else:
                downloaded += 1
            manifest_rows.append(entry)

    (out_dir / "manifest.json").write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
    return {
        "source_id": "include_hf_ccby",
        "license_spdx": "CC-BY-4.0",
        "words": sorted({m["word"] for m in manifest_rows}),
        "total_clips": len(manifest_rows),
        "downloaded": downloaded,
        "reused": reused,
        "status": "downloaded_and_verified",
    }


def download_source(source_id: str) -> Dict[str, Any]:
    """Download, verify checksum/integrity, extract, and record metadata for an allowed source."""
    ensure_data_layout()
    if source_id not in ONLINE_DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset source id '{source_id}'.")

    spec = ONLINE_DATASET_REGISTRY[source_id]
    if source_id == "include_hf_ccby":
        return download_include_hf_ccby()
    if not spec.get("download_allowed"):
        return {
            "source_id": source_id,
            "status": "skipped_manual_or_restricted",
            "license_spdx": spec.get("license_spdx"),
            "instructions": spec.get("manual_instructions", "Access restricted."),
        }

    if "download_url" not in spec:
        return {
            "source_id": source_id,
            "status": "use_category_downloader",
            "instructions": "Run `download-include-category` for specific Zenodo category ZIPs.",
        }

    target_dir = DATA_RAW_DIR / spec["raw_subdir"]
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_path = target_dir / spec["archive_name"]

    t0 = time.perf_counter()
    download_file_resumable(
        url=spec["download_url"],
        dest_path=archive_path,
        expected_bytes=spec.get("expected_bytes"),
        expected_sha256=spec.get("sha256"),
        parallel_streams=4,
    )
    extract_info = extract_and_verify_zip(archive_path, target_dir / "extracted")
    elapsed = round(time.perf_counter() - t0, 2)

    record = {
        "source_id": source_id,
        "name": spec["name"],
        "source_url": spec["source_url"],
        "license_spdx": spec["license_spdx"],
        "commercial_ok": spec["commercial_ok"],
        "modality": spec["modality"],
        "archive_path": str(archive_path),
        "archive_bytes": int(archive_path.stat().st_size),
        "extracted_dir": str(target_dir / "extracted"),
        "extract_info": extract_info,
        "attribution": spec["attribution"],
        "elapsed_seconds": elapsed,
        "status": "downloaded_and_verified",
    }
    return record


def download_include_category_zips(
    filenames: List[str],
    parallel_streams: int = 4,
) -> List[Dict[str, Any]]:
    """Fetch selected CC-BY-4.0 category ZIP archives from Zenodo Record 4010759 with MD5 check."""
    ensure_data_layout()
    meta_req = urllib.request.Request(
        "https://zenodo.org/api/records/4010759",
        headers={"User-Agent": "Signa-Dataset-Downloader/1.0"},
    )
    with urllib.request.urlopen(meta_req, timeout=30, context=SSL_CTX) as resp:
        record = json.loads(resp.read().decode("utf-8", errors="ignore"))

    file_map = {f["key"]: f for f in record.get("files", [])}
    out_dir = DATA_RAW_DIR / "include_zenodo_videos"
    results: List[Dict[str, Any]] = []

    for fname in filenames:
        if fname not in file_map:
            results.append({"file": fname, "status": "not_found_on_zenodo"})
            continue
        fmeta = file_map[fname]
        expected_size = int(fmeta.get("size", 0))
        checksum = str(fmeta.get("checksum", ""))
        md5_hex = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        dl_url = f"https://zenodo.org/api/records/4010759/files/{fname}/content"

        dest_zip = out_dir / fname
        download_file_resumable(
            url=dl_url,
            dest_path=dest_zip,
            expected_bytes=expected_size,
            expected_md5=md5_hex,
            parallel_streams=parallel_streams,
        )
        ex_info = extract_and_verify_zip(dest_zip, out_dir / "extracted" / dest_zip.stem)
        results.append(
            {
                "file": fname,
                "size_bytes": expected_size,
                "md5_verified": md5_hex,
                "extract_info": ex_info,
                "status": "downloaded_and_verified",
            }
        )
    return results


def write_dataset_manifests(download_results: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Generate/update `data/metadata/dataset_manifest.json` and `source_licenses.json`."""
    ensure_data_layout()
    lic_payload = {
        k: {
            "name": v["name"],
            "source_url": v["source_url"],
            "license_spdx": v["license_spdx"],
            "commercial_ok": v["commercial_ok"],
            "download_allowed": v["download_allowed"],
            "attribution": v.get("attribution", ""),
            "manual_instructions": v.get("manual_instructions", ""),
        }
        for k, v in ONLINE_DATASET_REGISTRY.items()
    }
    (DATA_METADATA_DIR / "source_licenses.json").write_text(
        json.dumps(lic_payload, indent=2), encoding="utf-8"
    )

    manifest_path = DATA_METADATA_DIR / "dataset_manifest.json"
    existing: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    sources_state: Dict[str, Any] = existing.get("sources", {})
    if download_results:
        for res in download_results:
            sid = res.get("source_id") or res.get("file")
            if sid:
                sources_state[sid] = res

    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "data_root": str(DATA_DIR),
        "sources": sources_state,
        "restricted_or_manual": [
            {"source_id": k, "name": v["name"], "reason": v.get("manual_instructions", "")}
            for k, v in ONLINE_DATASET_REGISTRY.items()
            if not v.get("download_allowed")
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Signa legal ISL dataset acquisition tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="List all cataloged online ISL datasets and license status.")

    dl_p = sub.add_parser("download", help="Download & verify allowed open datasets.")
    dl_p.add_argument(
        "--sources",
        nargs="+",
        default=["include50_rtislt", "ayesha_isl_alpha", "realsign62"],
        help="Source IDs to fetch cleanly.",
    )

    inc_p = sub.add_parser("download-include-category", help="Fetch Zenodo 4010759 CC-BY-4.0 category ZIPs.")
    inc_p.add_argument("--files", nargs="+", required=True, help="Category ZIP names e.g. Greetings_2of2.zip")

    args = parser.parse_args()
    if args.cmd == "list":
        print(json.dumps(ONLINE_DATASET_REGISTRY, indent=2))
    elif args.cmd == "download":
        results = []
        for sid in args.sources:
            print(f"[Signa Downloader] Processing source '{sid}'...")
            res = download_source(sid)
            results.append(res)
            print(f"  -> {res.get('status')}")
        manifest = write_dataset_manifests(results)
        print(f"Manifest saved cleanly ({len(manifest['sources'])} source entries).")
    elif args.cmd == "download-include-category":
        res = download_include_category_zips(args.files)
        write_dataset_manifests(res)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
