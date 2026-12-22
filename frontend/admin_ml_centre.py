"""
Signa – Private ML Training, Dataset Collection, Evaluation & Governance Centre (/admin).

Strictly guarded behind `backend.admin_auth` inside the private `/admin` route.
Public visitors on `/` never see dataset collection, model training, metrics, or continuous lab tools.
"""

from datetime import timedelta
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st

from backend.camera import probe_available_cameras
from backend.collect_data import (
    delete_gesture_samples,
    delete_single_sample,
    get_available_gestures,
    get_dataset_summary,
    list_gesture_samples,
    sanitize_label,
)
from backend.config import (
    BENCHMARKS_DIR,
    COLLECTED_DATA_DIR,
    CORE_GESTURES,
    DEFAULT_CAMERA_INDEX,
    FEATURE_MODES,
    ISL_CATEGORIES,
    ISL_GESTURE_CATALOG,
    MODEL_COMPARISON_FILE,
    MODEL_VERSIONS_DIR,
    PER_CLASS_REPORT_FILE,
    SAVED_MODEL_DIR,
    SEQUENCE_LENGTH,
    TRAINING_METRICS_FILE,
    get_catalog_entry,
)
from backend.continuous_recognition import (
    MILESTONE_DEFINITIONS,
    ContinuousGlossDecoder,
    compute_gloss_word_error_rate,
)
from backend.dataset_tools import (
    audit_dataset_quality,
    create_dataset_snapshot,
    export_dataset_backup,
    import_image_directory,
    import_video_directory,
    render_sample_filmstrip_rgb,
)
from backend.hand_detection import HandDetector
from backend.model_manager import (
    approve_and_promote_version,
    backup_active_model,
    list_model_versions,
)
from backend.preprocessing import preprocess_sequence
from backend.video_processor import CollectorCameraRunner
from model.sequence_models import MODEL_ARCHITECTURES, list_supported_architectures
from model.train import compare_architectures, train_and_evaluate
from utils.benchmark import run_pipeline_benchmark
from utils.evaluation import evaluate_saved_model


@st.cache_resource(show_spinner=False)
def get_collector_runner() -> CollectorCameraRunner:
    from frontend.public_site import get_hand_detector, get_webcam_manager

    return CollectorCameraRunner(
        webcam=get_webcam_manager(),
        detector=get_hand_detector(),
    )


def _hot_reload_public_recognizer() -> Dict[str, Any]:
    from frontend.public_site import get_recognizer, get_video_processor

    rec = get_recognizer()
    rec.refresh_model_state()
    proc = get_video_processor()
    if rec.is_model_available:
        proc.sequence_buffer.set_feature_mode(rec.feature_mode)
    return rec.get_status_summary()


def render_ml_admin_centre() -> None:
    """Render the private ML Training, Dataset, Governance & Benchmark studio inside /admin."""
    from frontend.public_site import get_recognizer

    rec = get_recognizer()
    rec.sync_with_disk()
    status = rec.get_status_summary()
    dataset_audit = audit_dataset_quality()

    st.caption(
        "Private ISL Research & Training Console — Changes stay staged until you explicitly "
        "approve & promote a trained model version to production."
    )

    m1, m2, m3, m4, m5 = st.columns(5, gap="small")
    m1.metric("Active Model", status["architecture"].upper() if status["ready"] else "Untrained")
    m2.metric("Active Version", str(status.get("model_version", "—")))
    m3.metric("Live Classes", str(len(status.get("class_names", []))))
    m4.metric("Dataset Samples", str(dataset_audit["total_samples"]))
    m5.metric(
        "Split Leakage Guard",
        "Session-Grouped Ready" if dataset_audit["session_grouped_ready"] else "Needs >=3 Sessions",
    )

    tabs = st.tabs(
        [
            "Vocabulary & Dataset",
            "Data Collection",
            "Training & Model Comparison",
            "Evaluation & Benchmarks",
            "Versions & Approval",
            "Continuous Sign Lab (Beta)",
        ]
    )

    with tabs[0]:
        _render_dataset_tab(dataset_audit)
    with tabs[1]:
        _render_collection_tab()
    with tabs[2]:
        _render_training_tab()
    with tabs[3]:
        _render_evaluation_and_benchmark_tab(status)
    with tabs[4]:
        _render_versions_tab()
    with tabs[5]:
        _render_continuous_lab_tab(rec)


def _render_dataset_tab(audit: Dict[str, Any]) -> None:
    left, right = st.columns([1.25, 1.0], gap="large")

    with left:
        st.markdown("#### Dataset Integrity & Leakage Audit")
        if audit["warnings"]:
            with st.expander(f"Dataset Readiness Notices ({len(audit['warnings'])})", expanded=True):
                for w in audit["warnings"]:
                    st.warning(w)
        else:
            st.success("All collected classes meet recommended multi-session leakage safeguards.")

        if audit["corrupted_files"]:
            st.error(f"Corrupted / invalid files detected: {len(audit['corrupted_files'])}")
            st.json(audit["corrupted_files"])

        if audit["classes"]:
            df_audit = pd.DataFrame(audit["classes"])
            st.dataframe(df_audit, width="stretch", hide_index=True)
        else:
            st.info("No valid collected samples found yet.")

        b1, b2 = st.columns(2, gap="small")
        with b1:
            if st.button("Export Dataset Backup (.zip)", key="ml_export_zip", type="secondary", width="stretch"):
                zip_path = export_dataset_backup()
                st.success(f"Backup exported to `{zip_path}`")
                st.download_button(
                    label="Download Backup ZIP",
                    data=zip_path.read_bytes(),
                    file_name=zip_path.name,
                    mime="application/zip",
                    key="ml_dl_zip",
                    width="stretch",
                )
        with b2:
            if st.button("Record Dataset Snapshot", key="ml_snap_ds", type="secondary", width="stretch"):
                snap = create_dataset_snapshot(note="Manual snapshot from Admin ML Centre")
                st.success(f"Snapshot `{snap['dataset_version_id']}` recorded (`{snap['total_samples']}` samples).")

        st.divider()
        st.markdown("#### Sample Inspector & Deletion")
        counts = get_dataset_summary()
        if counts:
            sel_label = st.selectbox("Inspect Class Samples", options=list(counts.keys()), key="ml_insp_cls")
            samples = list_gesture_samples(sel_label)
            if samples:
                df_samp = pd.DataFrame(samples)
                st.dataframe(
                    df_samp[["filename", "signer", "session_id", "hand_mode", "lighting", "sign_type", "source", "shape"]],
                    width="stretch",
                    hide_index=True,
                )
                sel_file = st.selectbox(
                    "Select Recording to Preview or Delete",
                    options=[s["path"] for s in samples],
                    format_func=lambda p: Path(p).name,
                    key="ml_insp_file",
                )
                p1, p2 = st.columns(2, gap="small")
                with p1:
                    if st.button("Preview Landmark Filmstrip", key="ml_prev_btn", width="stretch"):
                        try:
                            strip = render_sample_filmstrip_rgb(sel_file)
                            st.image(strip, caption=f"Recorded landmark keyframes: {Path(sel_file).name}", width="stretch")
                        except Exception as exc:
                            st.error(f"Preview failed: {exc}")
                with p2:
                    if st.button("Delete Selected Sample", key="ml_del_samp", type="secondary", width="stretch"):
                        delete_single_sample(sel_file)
                        st.success(f"Deleted `{Path(sel_file).name}`.")
                        st.rerun()

                if sel_label not in CORE_GESTURES:
                    if st.button(f"Delete Entire Class '{sel_label}'", key="ml_del_cls", type="secondary"):
                        n = delete_gesture_samples(sel_label)
                        st.warning(f"Removed {n} samples for `{sel_label}`.")
                        st.rerun()

    with right:
        st.markdown("#### 12-Category Verified ISL Catalog")
        cat_filter = st.selectbox("Filter Category", options=["All Categories"] + ISL_CATEGORIES, key="ml_cat_flt")
        counts_map = get_dataset_summary()
        cat_rows: List[Dict[str, Any]] = []
        for entry in ISL_GESTURE_CATALOG:
            if cat_filter != "All Categories" and entry["category"] != cat_filter:
                continue
            lbl = str(entry["label"])
            cat_rows.append(
                {
                    "Sign": lbl,
                    "Category": entry["category"],
                    "Type": entry["sign_type"],
                    "Hands": entry["hands"],
                    "Samples": counts_map.get(lbl, 0),
                    "Non-Manual": "Yes" if entry["requires_non_manual"] else "No",
                    "Source": entry["reference_source"],
                }
            )
        st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True, height=340)

        st.divider()
        st.markdown("#### Import Local Licensed Dataset (Offline)")
        st.caption(
            "Ingest user-downloaded legal datasets (e.g., INCLUDE-50 `.mp4` folders or licensed static ISL A–Z images) "
            "using canonical MediaPipe landmark extraction."
        )
        imp_type = st.radio("Import Source Format", ["Video Class Folders (INCLUDE)", "Static Image Folders"], horizontal=True, key="ml_imp_type")
        imp_dir = st.text_input("Local Folder Path (`<root>/<LABEL>/*`)", placeholder=r"D:\Downloads\INCLUDE50", key="ml_imp_dir")
        i1, i2, i3 = st.columns(3, gap="small")
        imp_hands = i1.selectbox("Hands", [2, 1], key="ml_imp_hands")
        imp_max = i2.number_input("Max Clips/Class", min_value=1, max_value=500, value=25, key="ml_imp_max")
        imp_src = i3.text_input("Source Tag", value="INCLUDE50_local", key="ml_imp_src")
        if st.button("Run Landmark Extraction Import", key="ml_imp_run", width="stretch"):
            if not imp_dir.strip():
                st.error("Provide a valid local directory path.")
            else:
                try:
                    with st.spinner("Extracting canonical MediaPipe landmarks from local media..."):
                        if imp_type.startswith("Video"):
                            res = import_video_directory(
                                Path(imp_dir.strip()),
                                hands=int(imp_hands),
                                max_per_class=int(imp_max),
                                source=imp_src.strip() or "INCLUDE_local",
                            )
                        else:
                            res = import_image_directory(
                                Path(imp_dir.strip()),
                                hands=int(imp_hands),
                                max_per_class=int(imp_max),
                                source=imp_src.strip() or "Static_ISL_local",
                            )
                    st.success(f"Imported {res['imported_sequences']} sequence(s) across {res['imported_classes']} classes.")
                    st.json(res)
                except Exception as exc:
                    st.error(f"Import failed: {exc}")


def _render_collection_tab() -> None:
    runner = get_collector_runner()
    snap = runner.get_snapshot()

    c_left, c_right = st.columns([1.1, 1.0], gap="large")
    with c_right:
        st.markdown("#### Recording Target & Metadata")
        available = get_available_gestures()
        mode_choice = st.radio("Target Mode", ["Verified ISL Catalog", "Custom Sign Label"], horizontal=True, key="col_tgt_mode")
        if mode_choice == "Verified ISL Catalog":
            target_label = st.selectbox("Select ISL Sign", options=available, key="col_sel_lbl")
        else:
            target_label = sanitize_label(st.text_input("Custom ISL Sign Label", placeholder="e.g., DRINK", key="col_cust_lbl"))

        cat_entry = get_catalog_entry(target_label)
        if cat_entry:
            st.info(
                f"**{target_label}** ({cat_entry.get('category', 'Custom')} | {cat_entry.get('hands', '1-Hand')} | "
                f"{str(cat_entry.get('sign_type', 'dynamic')).title()})\n\n"
                f"- **How to sign:** {cat_entry.get('how_to_sign')}\n"
                f"- **Non-manual / context note:** {cat_entry.get('non_manual_note')}\n"
                f"- **Reference:** {cat_entry.get('reference_source')}"
            )

        r1, r2, r3 = st.columns(3, gap="small")
        hands = r1.selectbox("Hand Capture", [1, 2], index=1 if (cat_entry.get("hands") == "2-Hand") else 0, key="col_hands")
        burst_count = r2.number_input("Samples/Burst", min_value=1, max_value=50, value=10, key="col_burst")
        sign_type = r3.selectbox("Sign Type", ["dynamic", "static"], index=1 if cat_entry.get("sign_type") == "static" else 0, key="col_stype")

        m1, m2, m3 = st.columns(3, gap="small")
        signer = m1.text_input("Signer ID", value="signer_01", key="col_signer")
        lighting = m2.selectbox("Lighting", ["normal", "bright", "low_light", "side_lit"], key="col_light")
        background = m3.selectbox("Background", ["standard", "cluttered", "plain_wall", "outdoor"], key="col_bg")

        v1, v2, v3 = st.columns(3, gap="small")
        speed = v1.selectbox("Signing Speed", ["normal", "slow", "fast"], key="col_spd")
        distance = v2.selectbox("Camera Distance", ["medium", "close", "far"], key="col_dist")
        handedness = v3.selectbox("Dominant Hand", ["right", "left", "both"], key="col_dom")

        capture_mm = st.checkbox(
            "Also capture upper-body Pose + Facial expression cues (`_mm.npz` for Multimodal mode)",
            value=False,
            key="col_mm",
        )

    with c_left:
        st.markdown("#### Webcam Collector Preview")
        if "col_camera_list" not in st.session_state and not snap.running:
            detected_cams = probe_available_cameras(max_indices=3)
            st.session_state["col_camera_list"] = detected_cams if detected_cams else [DEFAULT_CAMERA_INDEX]
        cams = st.session_state.get("col_camera_list", [DEFAULT_CAMERA_INDEX])
        cam_c1, cam_c2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
        cam_idx = cam_c1.selectbox("Camera Device", options=cams if cams else [DEFAULT_CAMERA_INDEX], key="col_cam")
        if cam_c2.button("Rescan", key="col_rescan", disabled=snap.running, width="stretch"):
            detected_cams = probe_available_cameras(max_indices=3)
            st.session_state["col_camera_list"] = detected_cams if detected_cams else [DEFAULT_CAMERA_INDEX]
            st.rerun()

        b1, b2, b3 = st.columns(3, gap="small")
        if b1.button("Start Collector Camera", key="col_start", type="primary", disabled=snap.running, width="stretch"):
            ok, msg = runner.start(
                camera_index=int(cam_idx),
                hands=int(hands),
                owner_session_id="admin_collector",
            )
            if not ok:
                st.error(msg)
            else:
                st.rerun()
        if b2.button("Record Sample Burst", key="col_rec", type="secondary", disabled=not snap.running or not target_label, width="stretch"):
            runner.trigger_recording(
                label=target_label,
                count=int(burst_count),
                hands=int(hands),
                signer=signer,
                lighting=lighting,
                background=background,
                signing_speed=speed,
                camera_distance=distance,
                handedness=handedness,
                sign_type=sign_type,
                capture_multimodal=bool(capture_mm),
            )
            st.rerun()
        if b3.button("Stop Camera", key="col_stop", type="secondary", disabled=not snap.running, width="stretch"):
            runner.stop()
            st.rerun()

        @st.fragment(run_every=timedelta(milliseconds=130) if snap.running else None)
        def _live_collector_feed() -> None:
            cur = runner.get_snapshot()
            if cur.last_error:
                st.error(cur.last_error)
            if cur.running and cur.annotated_frame_data_uri:
                st.markdown(
                    f"<img src='{cur.annotated_frame_data_uri}' style='width:100%; border-radius:10px; border:1px solid #DCE7EF;' />",
                    unsafe_allow_html=True,
                )
                hand_lbl = f"Detected: {cur.hands_count} hand(s) ({cur.handedness})" if cur.hand_detected else "No hand in frame"
                st.caption(f"{hand_lbl} | Buffered frames: {cur.frames_captured}/{cur.sequence_length} | Remaining in burst: {cur.burst_remaining}")
                if cur.feedback:
                    st.success(cur.feedback)
            else:
                st.info("Click **Start Collector Camera** to begin recording real ISL sequences across varied signers and lighting.")

        _live_collector_feed()


def _render_training_tab() -> None:
    c_cfg, c_cmp = st.columns([1.05, 1.0], gap="large")

    with c_cfg:
        st.markdown("#### Train Candidate ISL Classifier")
        arch = st.selectbox(
            "Model Architecture",
            options=list_supported_architectures(),
            format_func=lambda k: f"{k.upper()} — {MODEL_ARCHITECTURES[k]}",
            key="tr_arch",
        )
        feat_mode = st.selectbox(
            "Feature Schema",
            options=list(FEATURE_MODES.keys()),
            format_func=lambda m: f"{m} ({FEATURE_MODES[m]} dims)",
            index=0,
            key="tr_fmode",
        )
        p1, p2, p3 = st.columns(3, gap="small")
        epochs = p1.number_input("Max Epochs", min_value=5, max_value=120, value=35, key="tr_epochs")
        batch_sz = p2.number_input("Batch Size", min_value=4, max_value=64, value=16, key="tr_bs")
        min_samp = p3.number_input("Min Samples/Class", min_value=4, max_value=50, value=4, key="tr_min_s")

        a1, a2 = st.columns(2, gap="small")
        lr = a1.select_slider("Learning Rate", options=[1e-4, 3e-4, 5e-4, 1e-3, 2e-3], value=1e-3, key="tr_lr")
        aug_on = a2.checkbox("Apply training-split augmentation (`2x` jitter/scale/time-warp)", value=True, key="tr_aug")
        promote_now = st.checkbox(
            "Promote automatically after training (unchecked = safer candidate staging for review first)",
            value=False,
            key="tr_promote",
        )

        if st.button("Start Model Training", key="tr_start_btn", type="primary", width="stretch"):
            prog = st.progress(0.0, text="Preparing splits and initializing model...")

            def _cb(ep: int, total_ep: int, logs: Dict[str, float]) -> None:
                val_acc = logs.get("val_accuracy", 0.0) * 100.0
                prog.progress(min(1.0, ep / max(1, total_ep)), text=f"Epoch {ep}/{total_ep} | Val Acc: {val_acc:.1f}%")

            try:
                result = train_and_evaluate(
                    architecture=arch,
                    epochs=int(epochs),
                    batch_size=int(batch_sz),
                    learning_rate=float(lr),
                    min_samples_per_class=int(min_samp),
                    feature_mode=feat_mode,
                    augment_train=bool(aug_on),
                    promote_to_active=bool(promote_now),
                    progress_callback=_cb,
                )
                prog.progress(1.0, text="Training and evaluation complete.")
                if promote_now:
                    _hot_reload_public_recognizer()
                m = result["metrics"]
                st.success(
                    f"Trained `{result['version_id']}` ({result['status']}) — "
                    f"Test Acc: {m['test_accuracy'] * 100:.2f}% | Macro F1: {m['macro_f1']:.4f} | "
                    f"Latency: {m.get('inference_mean_ms', '—')} ms/seq"
                )
            except Exception as exc:
                st.error(f"Training failed: {exc}")

    with c_cmp:
        st.markdown("#### Multi-Model Architecture Comparison")
        st.caption(
            "Trains GRU, TCN, LSTM, and Static Posture on the IDENTICAL held-out split as "
            "candidate snapshots without affecting your currently live website model."
        )
        sel_archs = st.multiselect(
            "Architectures to Benchmark Fairly",
            options=list_supported_architectures(),
            default=["gru", "tcn", "lstm", "static_mlp"],
            key="cmp_archs",
        )
        cmp_epochs = st.number_input("Epochs per Model", min_value=5, max_value=80, value=25, key="cmp_epochs")
        if st.button("Run Fair Architecture Comparison", key="cmp_run_btn", type="secondary", width="stretch"):
            if not sel_archs:
                st.warning("Select at least one architecture.")
            else:
                try:
                    with st.spinner("Training and evaluating selected candidate architectures..."):
                        comp = compare_architectures(
                            architectures=sel_archs,
                            epochs=int(cmp_epochs),
                            batch_size=int(batch_sz),
                            learning_rate=float(lr),
                            min_samples_per_class=int(min_samp),
                            feature_mode=feat_mode,
                            augment_train=bool(aug_on),
                        )
                    st.success(
                        f"Comparison complete! Recommended winner: `{comp.get('recommended_architecture')}` "
                        f"(`{comp.get('recommended_version_id')}`). Promote it from the Versions tab."
                    )
                except Exception as exc:
                    st.error(f"Comparison failed: {exc}")

        if MODEL_COMPARISON_FILE.exists():
            try:
                comp_data = json.loads(MODEL_COMPARISON_FILE.read_text(encoding="utf-8"))
                st.caption(
                    f"Latest comparison ({comp_data.get('compared_at')}) | Schema: `{comp_data.get('feature_mode')}` | "
                    f"Split: `{comp_data.get('split_strategy')}`"
                )
                st.dataframe(pd.DataFrame(comp_data.get("results", [])), width="stretch", hide_index=True)
            except Exception:
                pass


def _render_evaluation_and_benchmark_tab(status: Dict[str, Any]) -> None:
    st.markdown("#### Model Evaluation Metrics & Diagnostics")
    metrics = status.get("metrics") or {}
    if not metrics and TRAINING_METRICS_FILE.exists():
        try:
            metrics = json.loads(TRAINING_METRICS_FILE.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    if not metrics:
        st.info("No active evaluation report found yet. Train a model first.")
    else:
        e1, e2, e3, e4, e5 = st.columns(5, gap="small")
        e1.metric("Held-Out Test Acc", f"{float(metrics.get('test_accuracy', 0.0)) * 100:.2f}%")
        e2.metric("Macro F1", f"{float(metrics.get('macro_f1', 0.0)):.4f}")
        e3.metric("Split Strategy", str(metrics.get("split_strategy", "—")))
        e4.metric(
            "Splits (Tr/Va/Te)",
            f"{metrics.get('train_samples', 0)}/{metrics.get('val_samples', 0)}/{metrics.get('test_samples', 0)}",
        )
        e5.metric("Latency (ms/seq)", str(metrics.get("inference_mean_ms", "—")))

        if st.button("Re-Run Active Model Evaluation & Per-Class Report", key="eval_rerun_btn", type="secondary"):
            try:
                evaluate_saved_model()
                st.success("Evaluation refreshed cleanly from held-out X_test split.")
                st.rerun()
            except Exception as exc:
                st.error(f"Evaluation error: {exc}")

        if PER_CLASS_REPORT_FILE.exists():
            try:
                rep = json.loads(PER_CLASS_REPORT_FILE.read_text(encoding="utf-8"))
                st.markdown("##### Per-Class Performance & Data Recommendations")
                st.dataframe(pd.DataFrame(rep.get("per_class_breakdown", [])), width="stretch", hide_index=True)
                cond = rep.get("condition_breakdown", {})
                if cond:
                    with st.expander("Accuracy by Signer, Lighting & Condition", expanded=False):
                        for field_name, rows in cond.items():
                            st.write(f"**{field_name.title()}**")
                            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            except Exception:
                pass

        c_img1, c_img2 = st.columns(2, gap="large")
        curves = SAVED_MODEL_DIR / "training_curves.png"
        cm_img = SAVED_MODEL_DIR / "confusion_matrix.png"
        if curves.exists():
            c_img1.image(str(curves), caption="Training & Validation Curves", width="stretch")
        if cm_img.exists():
            c_img2.image(str(cm_img), caption="Held-Out Test Confusion Matrix", width="stretch")

    st.divider()
    st.markdown("#### Real-Time CPU, Memory & FPS Optimization Benchmark")
    b1, b2 = st.columns([1.0, 2.0], gap="large")
    with b1:
        bench_frames = st.number_input("Benchmark Frames", min_value=35, max_value=150, value=60, key="bm_frames")
        if st.button("Run Real CPU & Latency Benchmark", key="bm_run_btn", type="primary", width="stretch"):
            with st.spinner("Measuring Baseline vs Optimized throughput, memory, and latency..."):
                run_pipeline_benchmark(num_frames=int(bench_frames), save_report=True)
            st.success("Benchmark completed cleanly.")
            st.rerun()
    with b2:
        latest_bm = BENCHMARKS_DIR / "latest_benchmark.json"
        if latest_bm.exists():
            try:
                bm = json.loads(latest_bm.read_text(encoding="utf-8"))
                rows = [
                    {"Profile": "Baseline (Unoptimized stride=1)", **bm.get("baseline_unoptimized", {})},
                    {"Profile": "Optimized Signa Pipeline", **bm.get("optimized_pipeline", {})},
                ]
                st.caption(
                    f"Measured `{bm.get('measured_at')}` | Speedup: **{bm.get('speedup_fps')}× FPS** | "
                    f"Frame latency reduction: **{bm.get('frame_latency_reduction_pct')}%**"
                )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            except Exception:
                pass


def _render_versions_tab() -> None:
    st.markdown("#### Model Version Registry, Approval & Rollback")
    versions = list_model_versions()
    if not versions:
        st.info("No saved model versions found yet.")
        return

    df_ver = pd.DataFrame(
        [
            {
                "Version ID": v["version_id"],
                "Status": v["status"].upper(),
                "Arch": str(v.get("architecture", "gru")).upper(),
                "Mode": v["feature_mode"],
                "Classes": v["num_classes"],
                "Dataset Snapshot": v.get("dataset_version_id", "—"),
                "Test Acc": f"{v['test_accuracy'] * 100:.2f}%" if v["test_accuracy"] is not None else "—",
                "Macro F1": f"{v['macro_f1']:.4f}" if v.get("macro_f1") is not None else "—",
                "Latency (ms)": v.get("inference_mean_ms", "—"),
                "Trained At": v["trained_at"],
            }
            for v in versions
        ]
    )
    st.dataframe(df_ver, width="stretch", hide_index=True)

    v1, v2 = st.columns([1.4, 1.0], gap="large")
    with v1:
        target_ver = st.selectbox(
            "Select Version to Approve / Rollback",
            options=[v["version_id"] for v in versions],
            key="ver_sel_id",
        )
        if st.button("Approve & Promote to Production (Hot-Reload Live Site)", key="ver_promote_btn", type="primary", width="stretch"):
            try:
                approve_and_promote_version(target_ver)
                new_status = _hot_reload_public_recognizer()
                st.success(
                    f"Promoted `{target_ver}` safely (prior model backed up) and hot-reloaded "
                    f"{len(new_status['class_names'])} classes on live `/` website."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Promotion failed: {exc}")
    with v2:
        if st.button("Create Untouched Backup of Active Model Now", key="ver_bkp_btn", type="secondary", width="stretch"):
            dest = backup_active_model(tag="manual_admin_backup")
            if dest:
                st.success(f"Active model backed up to `{dest}`.")
            else:
                st.warning("No active model found to back up.")


def _render_continuous_lab_tab(rec: Any) -> None:
    st.markdown("#### Phase 7 Milestone — Continuous Sign Segmentation & Gloss Decoding (Beta)")
    st.info(
        "**Milestone Distinction:** Isolated recognition (live `/`) classifies one sign at a time. "
        "This lab explores **continuous motion-energy boundary segmentation + CTC-style gloss decoding** "
        "and clearly distinguishes discrete **gloss sequences** from future full **grammatical ISL sentence translation**."
    )
    st.dataframe(pd.DataFrame(MILESTONE_DEFINITIONS), width="stretch", hide_index=True)

    if not rec.is_model_available:
        st.warning("Train or promote an active model first to run continuous gloss stream experiments.")
        return

    st.markdown("##### Test Continuous Gloss Segmentation on Held-Out Sequence Stream")
    avail_cls = list(rec.class_names)
    gloss_plan = st.multiselect(
        "Construct Test Gloss Sequence Stream (from real held-out recorded `.npy` clips + pause transitions)",
        options=avail_cls,
        default=avail_cls[: min(3, len(avail_cls))],
        key="cont_plan",
    )
    pause_frames = st.slider("Rest Pause Frames Between Signs", min_value=4, max_value=20, value=10, key="cont_pause")
    conf_thresh = st.slider("Continuous Segment Confidence Threshold", min_value=0.40, max_value=0.95, value=0.68, key="cont_conf")

    if st.button("Run Continuous Segmentation & Gloss Decoder", key="cont_run_btn", type="primary"):
        if not gloss_plan:
            st.warning("Pick at least 1 class.")
            return
        streams: List[np.ndarray] = []
        flags: List[bool] = []
        for g in gloss_plan:
            samples = list_gesture_samples(g)
            if not samples:
                continue
            raw_seq = np.load(samples[0]["path"]).astype(np.float32)
            proc_seq = preprocess_sequence(
                raw_seq,
                expected_length=rec.expected_seq_len,
                feature_mode=rec.feature_mode,
            )
            streams.append(proc_seq)
            flags.extend([True] * len(proc_seq))
            # Insert stationary pause transition frames
            pause_block = np.zeros((int(pause_frames), rec.expected_features), dtype=np.float32)
            streams.append(pause_block)
            flags.extend([False] * int(pause_frames))

        if not streams:
            st.error("Could not load recorded clips for selected classes.")
            return

        full_stream = np.concatenate(streams, axis=0)
        decoder = ContinuousGlossDecoder(
            recognizer=rec,
            confidence_threshold=float(conf_thresh),
            min_segment_frames=10,
            pause_gap_frames=max(4, int(pause_frames // 2)),
        )
        res = decoder.process_sequence_stream(full_stream, fps=30.0, hand_flags=flags)
        hyp = res.get("gloss_sequence", [])
        wer = compute_gloss_word_error_rate(gloss_plan, hyp)

        c1, c2, c3 = st.columns(3)
        c1.metric("Detected Motion Segments", str(res.get("segment_count", 0)))
        c2.metric("Expected vs Decoded Glosses", f"{len(gloss_plan)} -> {len(hyp)}")
        c3.metric("Stream Gloss WER", f"{wer * 100:.1f}%")
        st.write("**Reference Glosses:**", " → ".join(gloss_plan))
        st.write("**Decoded Gloss Sequence:**", " → ".join(hyp) if hyp else "None above threshold")
        if res.get("tokens"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Gloss": t.gloss,
                            "Confidence": t.confidence,
                            "Start (s)": t.start_time_s,
                            "End (s)": t.end_time_s,
                            "Frames": t.frame_count,
                        }
                        for t in res["tokens"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
