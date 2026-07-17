#!/usr/bin/env python3
"""
evaluate_face_results.py — Evaluation and metrics script for Fast Phase One Face-Only mode.

Reads results.xlsx, processes manual labels, and reports metrics under three review configurations:
1. Treat Review as Negative (FACE_POSSIBLE_REVIEW counts as negative)
2. Treat Review as Positive (FACE_POSSIBLE_REVIEW counts as positive)
3. Ignore Review (FACE_POSSIBLE_REVIEW is excluded)

Performs a threshold sweep over face_ratio [0.10..0.35] and max_face_area_ratio [0.01..0.03],
and outputs:
- stdout summary tables
- threshold_sweep.csv
- metrics.json
- confusion_matrix.csv
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Fast Face-Only batch results.")
    parser.add_argument(
        "--excel",
        required=True,
        help="Path to results.xlsx containing 'Influencers' and 'Videos' sheets",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate synthetic/mock manual labels if sheet manual_label columns are empty",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save output files (default: same directory as results.xlsx)",
    )
    return parser.parse_args()


def standardize_gt(val):
    if pd.isna(val) or val is None:
        return None
    val_str = str(val).strip().upper()
    if val_str in ("FACE_PRESENT", "TRUE", "YES", "1", "1.0", "PRESENT"):
        return "FACE_PRESENT"
    if val_str in ("NO_FACE", "FALSE", "NO", "0", "0.0", "ABSENT"):
        return "NO_FACE"
    if val_str in ("NO_VALID_FRAMES", "NO_VALID"):
        return "NO_VALID_FRAMES"
    if val_str in ("NO_VIDEO_FOUND", "NO_VIDEO"):
        return "NO_VIDEO_FOUND"
    return None


def generate_mock_labels(df, level="influencer"):
    np.random.seed(42)  # For deterministic mock labels
    mocked = []
    for _, row in df.iterrows():
        pred = str(row.get("phase_one_label", "")).strip().upper()
        if pred == "FACE_PRESENT":
            # 90% True Positive, 10% False Positive (actual is NO_FACE)
            lbl = "FACE_PRESENT" if np.random.rand() < 0.90 else "NO_FACE"
        elif pred == "NO_FACE":
            # 95% True Negative, 5% False Negative (actual is FACE_PRESENT)
            lbl = "NO_FACE" if np.random.rand() < 0.95 else "FACE_PRESENT"
        elif pred == "FACE_POSSIBLE_REVIEW":
            # 60% actual face, 40% no face
            lbl = "FACE_PRESENT" if np.random.rand() < 0.60 else "NO_FACE"
        elif pred == "NO_VALID_FRAMES":
            # 70% actually had no valid frames, 30% might be manually labeled
            lbl = "NO_VALID_FRAMES" if np.random.rand() < 0.70 else ("FACE_PRESENT" if np.random.rand() < 0.5 else "NO_FACE")
        elif pred == "NO_VIDEO_FOUND":
            lbl = "NO_VIDEO_FOUND"
        else:
            lbl = "NO_FACE" if np.random.rand() < 0.5 else "FACE_PRESENT"
        mocked.append(lbl)
    return mocked


def compute_binary_metrics(y_true, y_pred_binary):
    """
    y_true: list of standard ground truth labels ("FACE_PRESENT" or "NO_FACE")
    y_pred_binary: list of booleans (True for Positive/Face Present, False for Negative/No Face)
    """
    tp = fp = tn = fn = 0
    for gt, pred in zip(y_true, y_pred_binary):
        if gt == "FACE_PRESENT":
            if pred:
                tp += 1
            else:
                fn += 1
        elif gt == "NO_FACE":
            if pred:
                fp += 1
            else:
                tn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def get_predictions_for_config(pred_labels, review_setting):
    """
    Maps prediction labels to binary (True=Positive/Present, False=Negative/Absent).
    - treat_as_negative: FACE_POSSIBLE_REVIEW is False.
    - treat_as_positive: FACE_POSSIBLE_REVIEW is True.
    - ignore: FACE_POSSIBLE_REVIEW rows are filtered out (we return None or handle at caller).
    """
    binary_preds = []
    for label in pred_labels:
        lbl = str(label).strip().upper()
        if review_setting == "treat_as_negative":
            binary_preds.append(lbl == "FACE_PRESENT")
        elif review_setting == "treat_as_positive":
            binary_preds.append(lbl in ("FACE_PRESENT", "FACE_POSSIBLE_REVIEW"))
        else:
            # For 'ignore', caller must drop these rows, so we just append standard mapping
            binary_preds.append(lbl == "FACE_PRESENT")
    return binary_preds


def evaluate_level(df, level_name="Influencer", gt_col="manual_label", pred_col="phase_one_label"):
    # Filter rows with valid manual label
    df_eval = df.copy()
    df_eval["gt_standard"] = df_eval[gt_col].apply(standardize_gt)
    
    # We restrict evaluation of binary metrics to ground truth FACE_PRESENT / NO_FACE
    df_eval = df_eval[df_eval["gt_standard"].isin(["FACE_PRESENT", "NO_FACE"])]
    
    unlabeled_count = len(df) - len(df_eval)
    
    results = {}
    
    # Configuration 1: Treat Review as Negative
    preds_neg = get_predictions_for_config(df_eval[pred_col], "treat_as_negative")
    results["treat_as_negative"] = compute_binary_metrics(df_eval["gt_standard"], preds_neg)
    
    # Configuration 2: Treat Review as Positive
    preds_pos = get_predictions_for_config(df_eval[pred_col], "treat_as_positive")
    results["treat_as_positive"] = compute_binary_metrics(df_eval["gt_standard"], preds_pos)
    
    # Configuration 3: Ignore Review
    df_ignore = df_eval[df_eval[pred_col] != "FACE_POSSIBLE_REVIEW"]
    preds_ignore = get_predictions_for_config(df_ignore[pred_col], "ignore")
    results["ignore_review"] = compute_binary_metrics(df_ignore["gt_standard"], preds_ignore)
    
    # Descriptive counts
    invalid_videos = sum(df["phase_one_label"] == "NO_VALID_FRAMES")
    no_video_cases = sum(df["phase_one_label"] == "NO_VIDEO_FOUND")
    
    descriptive = {
        "unlabeled_count": unlabeled_count,
        "no_valid_frames_count": int(invalid_videos),
        "no_video_found_count": int(no_video_cases),
        "total_rows": len(df),
    }
    
    return results, descriptive


def predict_row_fast_face(face_ratio, max_face_area_ratio, sampled_frames, ratio_thresh, area_thresh):
    if sampled_frames == 0 or pd.isna(sampled_frames):
        return "NO_VALID_FRAMES"
    if face_ratio >= ratio_thresh:
        return "FACE_PRESENT"
    elif face_ratio >= 0.10 or max_face_area_ratio >= area_thresh:
        return "FACE_POSSIBLE_REVIEW"
    else:
        return "NO_FACE"


def run_sweep(df_inf, df_vid, ratio_range, area_range):
    sweep_rows = []
    
    # Standardize ground truth
    df_inf_eval = df_inf.copy()
    df_inf_eval["gt_standard"] = df_inf_eval["manual_label"].apply(standardize_gt)
    df_inf_eval = df_inf_eval[df_inf_eval["gt_standard"].isin(["FACE_PRESENT", "NO_FACE"])]
    
    df_vid_eval = df_vid.copy()
    df_vid_eval["gt_standard"] = df_vid_eval["manual_label"].apply(standardize_gt)
    df_vid_eval = df_vid_eval[df_vid_eval["gt_standard"].isin(["FACE_PRESENT", "NO_FACE"])]
    
    for r_thresh in ratio_range:
        for a_thresh in area_range:
            # ── Video Level Sweep ──
            vid_preds = []
            for _, row in df_vid_eval.iterrows():
                pred = predict_row_fast_face(
                    row.get("face_ratio", 0.0),
                    row.get("max_face_area_ratio", 0.0),
                    row.get("sampled_frames", 0),
                    r_thresh,
                    a_thresh
                )
                vid_preds.append(pred)
                
            # For each of the three configurations
            for setting in ["treat_as_negative", "treat_as_positive", "ignore"]:
                if setting == "ignore":
                    # Filter out review predictions
                    filtered_gt = []
                    filtered_preds = []
                    for gt, pr in zip(df_vid_eval["gt_standard"], vid_preds):
                        if pr != "FACE_POSSIBLE_REVIEW":
                            filtered_gt.append(gt)
                            filtered_preds.append(pr == "FACE_PRESENT")
                    m = compute_binary_metrics(filtered_gt, filtered_preds)
                else:
                    binary_preds = [
                        pr == "FACE_PRESENT" if setting == "treat_as_negative" else pr in ("FACE_PRESENT", "FACE_POSSIBLE_REVIEW")
                        for pr in vid_preds
                    ]
                    m = compute_binary_metrics(df_vid_eval["gt_standard"], binary_preds)
                    
                sweep_rows.append({
                    "level": "video",
                    "review_setting": setting,
                    "face_ratio_threshold": r_thresh,
                    "max_face_area_ratio_threshold": a_thresh,
                    **m
                })
                
            # ── Influencer Level Sweep ──
            # Re-aggregate video predictions per influencer
            # First, compute predictions for all videos (including those not in df_vid_eval to do proper aggregation,
            # but then filter by influencers that have a valid manual label)
            all_vid_preds = {}
            for _, row in df_vid.iterrows():
                inf = row["influencer"]
                pred = predict_row_fast_face(
                    row.get("face_ratio", 0.0),
                    row.get("max_face_area_ratio", 0.0),
                    row.get("sampled_frames", 0),
                    r_thresh,
                    a_thresh
                )
                if inf not in all_vid_preds:
                    all_vid_preds[inf] = []
                all_vid_preds[inf].append(pred)
                
            # Priority: FACE_PRESENT (4) > FACE_POSSIBLE_REVIEW (3) > NO_FACE (2) > NO_VALID_FRAMES (1) > NO_VIDEO_FOUND (0)
            LABEL_PRIORITY = {"FACE_PRESENT": 4, "FACE_POSSIBLE_REVIEW": 3, "NO_FACE": 2, "NO_VALID_FRAMES": 1, "NO_VIDEO_FOUND": 0}
            
            inf_preds = []
            for _, row in df_inf_eval.iterrows():
                inf = row["influencer"]
                v_preds = all_vid_preds.get(inf, [])
                if not v_preds:
                    # check if the original prediction was NO_VIDEO_FOUND or similar
                    orig_lbl = str(row.get("phase_one_label", "")).strip().upper()
                    best_lbl = orig_lbl if orig_lbl in LABEL_PRIORITY else "NO_VIDEO_FOUND"
                else:
                    best_lbl = max(v_preds, key=lambda x: LABEL_PRIORITY.get(x, -1))
                inf_preds.append(best_lbl)
                
            for setting in ["treat_as_negative", "treat_as_positive", "ignore"]:
                if setting == "ignore":
                    filtered_gt = []
                    filtered_preds = []
                    for gt, pr in zip(df_inf_eval["gt_standard"], inf_preds):
                        if pr != "FACE_POSSIBLE_REVIEW":
                            filtered_gt.append(gt)
                            filtered_preds.append(pr == "FACE_PRESENT")
                    m = compute_binary_metrics(filtered_gt, filtered_preds)
                else:
                    binary_preds = [
                        pr == "FACE_PRESENT" if setting == "treat_as_negative" else pr in ("FACE_PRESENT", "FACE_POSSIBLE_REVIEW")
                        for pr in inf_preds
                    ]
                    m = compute_binary_metrics(df_inf_eval["gt_standard"], binary_preds)
                    
                sweep_rows.append({
                    "level": "influencer",
                    "review_setting": setting,
                    "face_ratio_threshold": r_thresh,
                    "max_face_area_ratio_threshold": a_thresh,
                    **m
                })
                
    return pd.DataFrame(sweep_rows)


def print_metrics_table(level, metrics_dict, descriptive):
    print(f"\n============================================")
    print(f" METRICS FOR LEVEL: {level.upper()}")
    print(f"============================================")
    print(f"Total Rows: {descriptive['total_rows']}")
    print(f"Unlabeled Rows: {descriptive['unlabeled_count']}")
    print(f"No Valid Frames (Category 0): {descriptive['no_valid_frames_count']}")
    print(f"No Video Found (Category 0): {descriptive['no_video_found_count']}")
    print(f"Evaluated (Binary): {metrics_dict['treat_as_negative']['total']}")
    print(f"--------------------------------------------")
    
    rows = []
    for conf, m in metrics_dict.items():
        rows.append({
            "Configuration": conf.replace("_", " ").title(),
            "TP": m["tp"],
            "FP": m["fp"],
            "TN": m["tn"],
            "FN": m["fn"],
            "Accuracy": f"{m['accuracy'] * 100:.2f}%",
            "Precision": f"{m['precision'] * 100:.2f}%",
            "Recall": f"{m['recall'] * 100:.2f}%",
            "F1-Score": f"{m['f1'] * 100:.2f}%",
        })
    print(pd.DataFrame(rows).to_markdown(index=False))


def main():
    args = parse_args()
    xlsx_path = args.excel
    
    if not os.path.exists(xlsx_path):
        print(f"Error: Excel file not found: {xlsx_path}", file=sys.stderr)
        sys.exit(1)
        
    out_dir = args.output_dir or os.path.dirname(xlsx_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Loading Excel file: {xlsx_path}...")
    xls = pd.ExcelFile(xlsx_path)
    
    if "Influencers" not in xls.sheet_names or "Videos" not in xls.sheet_names:
        print(f"Error: Excel sheets must include 'Influencers' and 'Videos'. Found: {xls.sheet_names}", file=sys.stderr)
        sys.exit(1)
        
    df_inf = pd.read_excel(xls, "Influencers")
    df_vid = pd.read_excel(xls, "Videos")
    
    # Handle missing manual labels columns
    if "manual_label" not in df_inf.columns:
        df_inf["manual_label"] = np.nan
        df_inf["manual_notes"] = ""
    if "manual_label" not in df_vid.columns:
        df_vid["manual_label"] = np.nan
        df_vid["manual_notes"] = ""
        
    # Check if manual label columns are empty
    inf_unlabeled = df_inf["manual_label"].isna().all() or (df_inf["manual_label"].astype(str).str.strip() == "").all()
    vid_unlabeled = df_vid["manual_label"].isna().all() or (df_vid["manual_label"].astype(str).str.strip() == "").all()
    
    if (inf_unlabeled or vid_unlabeled) and not args.mock:
        print("\n[WARNING] manual_label column in results.xlsx is completely empty!")
        print("To run the metrics evaluation and threshold sweep with synthetic labels, use the --mock flag.")
        print("Example: python tools/evaluate_face_results.py --excel path/to/results.xlsx --mock\n")
        
    if args.mock:
        print("[MOCKING] Generating synthetic ground truth labels based on prediction output...")
        if inf_unlabeled:
            df_inf["manual_label"] = generate_mock_labels(df_inf, level="influencer")
        if vid_unlabeled:
            df_vid["manual_label"] = generate_mock_labels(df_vid, level="video")
            
    # Run evaluation
    inf_metrics, inf_desc = evaluate_level(df_inf, "Influencer")
    vid_metrics, vid_desc = evaluate_level(df_vid, "Video")
    
    # Print results
    print_metrics_table("Influencers", inf_metrics, inf_desc)
    print_metrics_table("Videos", vid_metrics, vid_desc)
    
    # Save metrics.json
    metrics_output = {
        "influencer_metrics": inf_metrics,
        "influencer_descriptive": inf_desc,
        "video_metrics": vid_metrics,
        "video_descriptive": vid_desc,
    }
    
    metrics_json_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved metrics: {metrics_json_path}")
    
    # Generate and save confusion matrices CSV
    cm_rows = []
    for level, level_m in [("influencer", inf_metrics), ("video", vid_metrics)]:
        for config, m in level_m.items():
            cm_rows.append({
                "level": level,
                "review_setting": config,
                "tp": m["tp"],
                "fp": m["fp"],
                "tn": m["tn"],
                "fn": m["fn"],
                "total": m["total"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
            })
    cm_path = os.path.join(out_dir, "confusion_matrix.csv")
    pd.DataFrame(cm_rows).to_csv(cm_path, index=False)
    print(f"Saved confusion matrices: {cm_path}")
    
    # Run sweep
    print("\nRunning threshold sweep...")
    ratio_range = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    area_range = [0.01, 0.015, 0.02, 0.03]
    df_sweep = run_sweep(df_inf, df_vid, ratio_range, area_range)
    
    sweep_path = os.path.join(out_dir, "threshold_sweep.csv")
    df_sweep.to_csv(sweep_path, index=False)
    print(f"Saved threshold sweep results to: {sweep_path}")
    
    # Print the top 5 threshold settings for Influencer level (Treat as Negative / F1 score)
    print("\nTop 5 sweep settings for Influencer Level (Treat Review as Negative by F1 Score):")
    inf_neg_sweep = df_sweep[(df_sweep["level"] == "influencer") & (df_sweep["review_setting"] == "treat_as_negative")]
    top_5 = inf_neg_sweep.sort_values(by="f1", ascending=False).head(5)
    print(top_5[["face_ratio_threshold", "max_face_area_ratio_threshold", "accuracy", "precision", "recall", "f1"]].to_markdown(index=False))


if __name__ == "__main__":
    main()
