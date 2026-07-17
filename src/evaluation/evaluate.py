import os
import sys
import time
import json
import logging
from typing import Dict, Any, List

# Add project root to sys.path to allow imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classifier.interface import classify_video
from src.shared.runtime_paths import get_output_dir

# Set up simple logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate")

# Define ground truth for the mock sample dataset
# (All sample files in data/sample/ are copies of the Intel CC-BY talking head video, which is Category 1)
GROUND_TRUTH = {
    "sample_video.mp4": {"category": 1, "has_face": True, "speaking": True},
    "post_1001.mp4": {"category": 1, "has_face": True, "speaking": True},
    "post_1002.mp4": {"category": 1, "has_face": True, "speaking": True}
}

def scan_sample_videos() -> List[str]:
    """Scan the data/sample directory for MP4 video files."""
    sample_dir = os.path.join(PROJECT_ROOT, "data", "sample")
    videos = []
    if not os.path.exists(sample_dir):
        logger.error("Sample directory %s does not exist!", sample_dir)
        return videos
        
    for root, _, files in os.walk(sample_dir):
        for file in files:
            if file.endswith(".mp4"):
                videos.append(os.path.join(root, file))
    return videos

def run_evaluation() -> Dict[str, Any]:
    """Run classification over all sample videos and evaluate metrics."""
    videos = scan_sample_videos()
    if not videos:
        logger.error("No sample videos found for evaluation.")
        return {}
        
    logger.info("Starting evaluation over %d sample video(s)...", len(videos))
    results = []
    total = len(videos)
    correct_category = 0
    correct_face = 0
    correct_speaking = 0
    total_face_conf = 0.0
    total_voice_conf = 0.0
    sources_seen = set()
    
    t_start = time.time()
    
    for idx, vpath in enumerate(videos, 1):
        filename = os.path.basename(vpath)
        logger.info("[%d/%d] Evaluating: %s", idx, total, filename)
        
        # Get ground truth
        truth = GROUND_TRUTH.get(filename, {"category": 1, "has_face": True, "speaking": True})
        
        try:
            res = classify_video(vpath)
            raw = res.get("raw_results", {})
            source = raw.get("source", "unknown")
            sources_seen.add(source)
            
            pred_cat = res.get("category", 5)
            pred_face = res.get("has_face", False)
            pred_speaking = res.get("speaking", False)
            
            is_cat_correct = (pred_cat == truth["category"])
            is_face_correct = (pred_face == truth["has_face"])
            is_speaking_correct = (pred_speaking == truth["speaking"])
            
            if is_cat_correct:
                correct_category += 1
            if is_face_correct:
                correct_face += 1
            if is_speaking_correct:
                correct_speaking += 1
                
            total_face_conf += res.get("face_confidence", 0.0)
            total_voice_conf += res.get("voice_confidence", 0.0)
            
            results.append({
                "filename": filename,
                "path": vpath,
                "source": source,
                "ground_truth": truth,
                "prediction": {
                    "category": pred_cat,
                    "has_face": pred_face,
                    "speaking": pred_speaking,
                    "face_confidence": res.get("face_confidence", 0.0),
                    "voice_confidence": res.get("voice_confidence", 0.0),
                    "reason": res.get("reason", "")
                },
                "match": {
                    "category": is_cat_correct,
                    "face": is_face_correct,
                    "speaking": is_speaking_correct
                }
            })
        except Exception as e:
            logger.error("Failed to process %s: %s", filename, e)
            results.append({
                "filename": filename,
                "path": vpath,
                "error": str(e)
            })
            
    t_elapsed = time.time() - t_start
    processed = len([r for r in results if "error" not in r])
    
    accuracy_category = (correct_category / processed * 100.0) if processed > 0 else 0.0
    accuracy_face = (correct_face / processed * 100.0) if processed > 0 else 0.0
    accuracy_speaking = (correct_speaking / processed * 100.0) if processed > 0 else 0.0
    
    avg_face_conf = (total_face_conf / processed) if processed > 0 else 0.0
    avg_voice_conf = (total_voice_conf / processed) if processed > 0 else 0.0
    
    evaluation_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": os.getenv("CLASSIFIER_BACKEND", "local"),
        "sources_seen": list(sources_seen),
        "total_videos": total,
        "processed_successfully": processed,
        "failed_count": total - processed,
        "elapsed_seconds": round(t_elapsed, 2),
        "metrics": {
            "category_accuracy_pct": round(accuracy_category, 1),
            "face_detection_accuracy_pct": round(accuracy_face, 1),
            "speaking_detection_accuracy_pct": round(accuracy_speaking, 1),
            "avg_face_confidence": round(avg_face_conf, 3),
            "avg_voice_confidence": round(avg_voice_conf, 3)
        },
        "details": results
    }
    
    # Save report
    output_dir = get_output_dir()
    os.makedirs(output_dir, exist_ok=True)
    report_json_path = os.path.join(output_dir, "evaluation_report.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)
        
    # Generate Markdown Report
    report_md_path = os.path.join(output_dir, "evaluation_report.md")
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# Classifier Coverage Evaluation Report\n\n")
        f.write("> [!NOTE]\n")
        f.write("> **Dataset Scope Constraint**: The packaged local sample dataset contains permissively licensed test media representing Category 1 (talking head videos). Metrics reflect pipeline validation over this set. Real-world validation across all five categories can be run by pointing `DATA_SOURCE=scrape` or `pcloud` to dynamic profile lists.\n\n")
        f.write(f"- **Date**: {evaluation_summary['timestamp']}\n")
        f.write(f"- **Backend**: `{evaluation_summary['backend']}`\n")
        f.write(f"- **Source Drivers**: `{', '.join(evaluation_summary['sources_seen'])}`\n")
        f.write(f"- **Runtime**: {evaluation_summary['elapsed_seconds']} seconds\n\n")
        
        f.write("## Summary Metrics\n\n")
        f.write("| Metric | Score / Value |\n")
        f.write("| --- | --- |\n")
        f.write(f"| Total Videos | {evaluation_summary['total_videos']} |\n")
        f.write(f"| Successfully Processed | {evaluation_summary['processed_successfully']} |\n")
        f.write(f"| Failed | {evaluation_summary['failed_count']} |\n")
        f.write(f"| Category Classification Accuracy | {evaluation_summary['metrics']['category_accuracy_pct']}% |\n")
        f.write(f"| Face Detection Accuracy | {evaluation_summary['metrics']['face_detection_accuracy_pct']}% |\n")
        f.write(f"| Speaking Detection Accuracy | {evaluation_summary['metrics']['speaking_detection_accuracy_pct']}% |\n")
        f.write(f"| Average Face Confidence | {evaluation_summary['metrics']['avg_face_confidence']} |\n")
        f.write(f"| Average Voice Confidence | {evaluation_summary['metrics']['avg_voice_confidence']} |\n\n")
        
        f.write("## Video Details\n\n")
        f.write("| File | Source | True Cat | Pred Cat | Face (True/Pred) | Speaking (True/Pred) | Notes |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        for r in results:
            if "error" in r:
                f.write(f"| {r['filename']} | - | - | - | - | - | ERROR: {r['error']} |\n")
            else:
                gt = r["ground_truth"]
                pr = r["prediction"]
                f.write(
                    f"| {r['filename']} | `{r['source']}` | "
                    f"Cat {gt['category']} | Cat {pr['category']} | "
                    f"{gt['has_face']} / {pr['has_face']} | "
                    f"{gt['speaking']} / {pr['speaking']} | {pr['reason']} |\n"
                )
                
    print("\n" + "="*60)
    print("             CLASSIFIER EVALUATION SUMMARY")
    print("="*60)
    print(f"Backend: {evaluation_summary['backend'].upper()}")
    print(f"Source Drivers: {', '.join(evaluation_summary['sources_seen'])}")
    print(f"Accuracy (Category): {accuracy_category:.1f}%")
    print(f"Accuracy (Face):     {accuracy_face:.1f}%")
    print(f"Accuracy (Speaking): {accuracy_speaking:.1f}%")
    print(f"Avg Face Conf:       {avg_face_conf:.3f}")
    print(f"Avg Voice Conf:      {avg_voice_conf:.3f}")
    print("="*60)
    print(f"Full JSON report saved to:  {report_json_path}")
    print(f"Markdown report saved to:   {report_md_path}")
    print("="*60 + "\n")
    
    return evaluation_summary

if __name__ == "__main__":
    run_evaluation()
