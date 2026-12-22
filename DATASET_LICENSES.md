# Dataset Licenses & Legal Compliance Policy (`Signa`)

Signa maintains strict provenance tracking under `data/metadata/source_licenses.json` and `data/metadata/dataset_manifest.json`. Only datasets with verified open licenses compatible with local training are automatically fetched.

---

## 1. License Compatibility Classification

| License | Commercial Deployment | Redistribution / Adaptation | Attribution Required | Automatically Downloaded by Signa? | Datasets Covered |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CC0-1.0** (Public Domain) | Yes | Yes | Optional *(citation appreciated)* | **Yes** | `RealSign62/RealSign-Indian-Sign-Language-Dataset` |
| **Apache-2.0** | Yes | Yes (must preserve LICENSE/NOTICE) | Yes | **Yes** *(variant check enforced)* | `ayesha-hannure/Indian-Sign-Language-dataset` |
| **CC BY 4.0** | Yes | Yes | Yes (cite original authors & indicate changes) | **Yes** *(direct Zenodo API)* | **INCLUDE / INCLUDE-50** (`Zenodo 4010759`) |
| **CC BY 4.0** *(CDN browser download)* | Yes | Yes | Yes | Manual browser download (`403` to bare HTTP client) | `ISLVT` (`Mendeley 98mzk82wbb`), `ISLAN` (`Mendeley rc349j45m5`) |
| **AFL-3.0** *(Gated)* | Research/Academic per terms | Gated Hugging Face repo | Yes | **No** *(requires gating acceptance & auth token)* | `Exploration-Lab/CISLR` |
| **CC BY-NC-SA 4.0** | **No** *(Non-Commercial only)* | Research/Non-commercial ShareAlike | Yes | **No** *(excluded from production pipeline)* | `Exploration-Lab/iSign` |
| **Academic / Institutional Review Only** | **No** | Prohibited without written consent | Yes | **No** *(credential-gated)* | `FDMSE-ISL`, `IIITA-ROBITA` |
| **Government Dictionary Copyright** | **No** *(Bulk repackaging prohibited)* | Educational viewing / hyperlinking only | Yes | **No** *(never scraped)* | `ISLRTC Dictionary`, `Data.gov_Rencoded` mirror |

---

## 2. Attribution Notices for Automatically Downloaded Datasets

1. **RealSign62 ISL Fingerspelled Alphabets (`CC0-1.0`):**
   - Source: `https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset`
   - Public Domain (`CC0-1.0`); cite repository authors per `CITATION.cff` in academic publications.
2. **INCLUDE Dynamic ISL Word Dataset (`CC BY 4.0`):**
   - Source: `https://zenodo.org/record/4010759` and `https://github.com/AI4Bharat/INCLUDE`
   - Citation: *Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, and Mitesh Khapra. "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition", ACM Multimedia (MM '20), 2020.*
3. **`ayesha-hannure` ISL Alphabet Dataset (`Apache-2.0`):**
   - Source: `https://github.com/ayesha-hannure/Indian-Sign-Language-dataset`
   - Preserves `Apache-2.0` `LICENSE` notice alongside `data/raw/ayesha_isl_alpha/`.

---

## 3. Data Integrity & Non-Contamination Policy

- Every downloaded archive is verified via **SHA-256 or MD5 checksum**, inspected for archive/image/video corruption, and hashed per file to deduplicate identical samples.
- **Static image datasets are NEVER duplicated across 30 frames to simulate fake videos.** They flow strictly through the **Static Classifier Branch**, keeping the **GRU Dynamic Sequence Branch** pure for real motion videos (`INCLUDE` + Signa live webcam sequences).
- **Variant Verification:** Static alphabet datasets (`RealSign62` vs `ayesha-hannure`) are audited by MediaPipe hand counts (checking 2-hand ISL vs 1-hand ASL signatures) before deciding whether to combine or train on verified ISL-consistent classes.
