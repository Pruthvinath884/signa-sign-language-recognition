# Signa – Indian Sign Language (ISL) Vocabulary Inventory (Phase 3)

Generated directly from `data/metadata/vocabulary_inventory.json` (`2026-12-22`). Signa strictly separates external dictionary counts from classes that actually have downloaded, processed, and evaluated training data.

---

## 1. Honest Vocabulary Funnel Summary

| Funnel Stage | Count | Clarifying Scope |
| :--- | :---: | :--- |
| **External Lexicons Documented** | `10,000+` / `2,002` / `~4,700` / `263` | ISLRTC (`10,000+`), FDMSE (`2,002` restricted), CISLR (`~4,700` gated), full INCLUDE (`263` CC BY 4.0) — **NOT claimed as trained** |
| **Catalog & Downloaded Unique Signs Documented** | **`114`** | Signa catalog + INCLUDE-50 + `include_hf_ccby` (`CC BY 4.0`) + RealSign62 + Ayesha audit |
| **Accessible Downloaded Classes (Dynamic)** | **`57`** | `INCLUDE-50` (`50` words) + `Signa Core 4` (`HELLO`/`THANK_YOU` merged) + `INCLUDE` HF `CC BY 4.0` (`FRIEND`, `HOSPITAL`, `MARKET`, `OKAY`, `SCHOOL`) |
| **Accessible Downloaded Classes (Static)** | **`26`** | `RealSign62` (`A`–`Z` ISL fingerspelling, ISLRTC chart geometry); `ayesha_isl_alpha` excluded after variant audit |
| **Total Unique Accessible Signs (`Dynamic ∪ Static`)** | **`82`** | Unique across dynamic + static (`I` overlaps between Pronoun `I` and letter `I`) |
| **Successfully Processed Classes** | **`82`** (`57` dynamic + `26` static) | `1,101` dynamic sequences (`758 train / 125 val / 218 test` incl. val reject) + `37,392` static landmark frames (`30,616 train / 2,697 val / 4,079 test` incl. L/R mirror symmetry & `_NONE_`) |
| **Trained & Promoted Active Classes** | **`82`** (`57` dynamic + `26` static) | Active `v_20261222_141525_stage4_full52` BiGRU/GRU (`57` + `_NONE_` reject) + `static_sign_model.keras` (`26` + `_NONE_` reject) |
| **Catalog Signs Still Needing Recordings** | **`32`** | Documented below; require multi-signer recording or additional Zenodo category video downloads |

---

## 2. Deployed Dynamic GRU Vocabulary (`57` Classes)

- **Core Responses & Greetings:** `HELLO`, `YES`, `NO`, `THANK_YOU`, `OKAY`, `GOOD_MORNING`, `GOOD`, `HAPPY`
- **Pronouns & People:** `I`, `IT`, `YOU_PLURAL`, `FATHER`, `BROTHER`, `FRIEND`, `BOY`, `GIRL`, `PRIEST`, `TEACHER`
- **Places & Objects:** `BANK`, `COURT`, `HOUSE`, `HOSPITAL`, `MARKET`, `SCHOOL`, `STORE_OR_SHOP`, `CAR`, `TRAIN_TICKET`, `CELL_PHONE`, `FAN`, `PEN`, `PAINT`, `WINDOW`, `HAT`, `SHOES`, `T_SHIRT`
- **Time & Seasons:** `MONDAY`, `TIME`, `YEAR`, `SUMMER`, `FALL`
- **Animals, Colours & Adjectives:** `BIRD`, `COW`, `DOG`, `BLACK`, `RED`, `WHITE`, `BIG_LARGE`, `DRY`, `HOT`, `LONG`, `LOUD`, `NEW`, `QUIET`, `SHORT`, `SMALL_LITTLE`
- **Society:** `DEATH`, `ELECTION`

---

## 3. Deployed Static ISL Fingerspelling Branch (`26` Classes — `RealSign62`, `CC0-1.0`)

`A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z`

---

## 4. Documented Catalog Signs Still Requiring Additional Recordings (`32` Classes)

`NAMASTE`, `WELCOME`, `BYE`, `PLEASE`, `SORRY`, `HELP`, `I_ME`, `YOU`, `NAME`, `STOP`, `FAMILY`, `MOTHER`, `WATER`, `FOOD`, `HOME`, `BOOK`, `ONE`, `TWO`, `THREE`, `FIVE`, `TODAY`, `TOMORROW`, `LEFT`, `RIGHT`, `BAD`, `WHAT`, `WHERE`, `MORE`, `COME`, `GO`, `WAIT`, `WORK`.

To add any of these signs, either collect `>= 20` multi-session clips via `/admin` -> **Data Collection** (`python -m backend.collect_data`) or download matching `CC BY 4.0` INCLUDE category ZIPs (`Greetings_1of2.zip`, `Days_and_Time_*.zip`, `Pronouns_*.zip`, `Home_*.zip`) from Zenodo Record `4010759`.
