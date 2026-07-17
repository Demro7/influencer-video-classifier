import uuid
import json
import os
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.shared.safe_logger import get_safe_logger
from src.shared.runtime_paths import get_temp_dir, get_output_dir
from src.shared.local_scanner import (
    find_videos_recursively,
    normalize_local_path,
    scan_campaign_folder,
    is_video_file,
)
from src.api.state import RUN_RESULTS, RUN_PROGRESS
from src.api.tasks import (
    process_local_videos_task,
    process_local_path_task,
    process_campaign_task,
    _process_batch_async,
)

logger = get_safe_logger("api_routes")
router = APIRouter()

# ── Request Models ────────────────────────────────────────────────────────────

class RunRequest(BaseModel):
    company: str
    brand: str
    campaign: str
    campaign_decision_focus: Optional[str] = "BALANCED"
    enable_early_exit: Optional[bool] = True

class ScanLocalRequest(BaseModel):
    path: str
    influencer: Optional[str] = None
    platform: Optional[str] = None

class RunLocalPathRequest(BaseModel):
    path: str
    influencer: Optional[str] = None
    platform: Optional[str] = None

class AnalyzeCampaignVideosRequest(BaseModel):
    candidate_video_paths: List[str]
    campaign_brief: str
    reference_video_path: Optional[str] = None
    reference_transcript: Optional[str] = None
    candidate_transcripts: Optional[Any] = None
    output_json_path: Optional[str] = None
    output_excel_path: Optional[str] = None
    brand_aliases: Optional[Dict[str, List[str]]] = None
    campaign_brief_raw: Optional[str] = None
    optimize_brief_flag: bool = True
    brief_evaluation_mode: Optional[str] = "raw_with_optimized_metadata"
    campaign_brief_raw_hash: Optional[str] = None
    optimized_brief_source_hash: Optional[str] = None
    brand_logo_reference_image: Optional[str] = None

class CampaignRunRequest(BaseModel):
    campaign_path: str
    campaign_decision_focus: Optional[str] = "BALANCED"
    enable_early_exit: Optional[bool] = True

# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/health")
def health_check():
    """Health check endpoint for Docker and load balancers."""
    import torch
    return {
        "status": "healthy",
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }

@router.get("/progress/{run_id}")
def get_progress(run_id: str):
    if run_id not in RUN_PROGRESS:
        raise HTTPException(status_code=404, detail="Run ID not found")
    return RUN_PROGRESS[run_id]

@router.post("/stop/{run_id}")
def stop_run(run_id: str):
    if run_id in RUN_PROGRESS:
        RUN_PROGRESS[run_id]["stop"] = True
        RUN_PROGRESS[run_id]["done"] = True
        return {"status": "stopping", "run_id": run_id}
    raise HTTPException(status_code=404, detail="Run ID not found")

@router.get("/results/{run_id}")
def get_results(run_id: str):
    if run_id not in RUN_RESULTS:
        raise HTTPException(status_code=404, detail="Results not found")
    return RUN_RESULTS[run_id]

@router.get("/results/{run_id}/excel")
def get_results_excel(run_id: str):
    # Returns generated excel if exists
    run_dir = os.path.join(get_output_dir(), "runs", run_id)
    excel_path = os.path.join(run_dir, "Classification_Task_Results.xlsx")
    if os.path.exists(excel_path):
        return FileResponse(excel_path, filename=f"Classification_Results_{run_id}.xlsx")
    raise HTTPException(status_code=404, detail="Excel results not found")

@router.post("/run-local")
async def run_local(background_tasks: BackgroundTasks, videos: List[UploadFile] = File(...), paths: str = Form(...)):
    path_list = json.loads(paths)

    run_id = str(uuid.uuid4())
    RUN_PROGRESS[run_id] = {"processed": 0, "total": len(path_list), "done": False, "stop": False, "latest_result": None}
    RUN_RESULTS[run_id] = []
    
    temp_uploads_dir = os.path.join(get_temp_dir(), "temp_uploads")
    os.makedirs(temp_uploads_dir, exist_ok=True)
    
    saved_files = []
    for video_file in videos:
        safe_filename = f"{uuid.uuid4()}_{os.path.basename(video_file.filename)}"
        local_path = os.path.abspath(os.path.join(temp_uploads_dir, safe_filename))
        
        content = await video_file.read()
        with open(local_path, "wb") as f:
            f.write(content)
            
        saved_files.append(local_path)

    background_tasks.add_task(process_local_videos_task, run_id, saved_files, path_list)
    return {"run_id": run_id, "status": "processing"}

@router.post("/run-local-path")
def run_local_path_route(background_tasks: BackgroundTasks, req: RunLocalPathRequest):
    normalized = normalize_local_path(req.path)
    if not os.path.exists(normalized):
        raise HTTPException(status_code=404, detail=f"Path not found: {normalized}")
    
    videos = find_videos_recursively(normalized) if os.path.isdir(normalized) else [normalized]
    if not videos:
        raise HTTPException(status_code=404, detail="No video files found")
        
    run_id = str(uuid.uuid4())
    RUN_PROGRESS[run_id] = {"processed": 0, "total": len(videos), "done": False, "stop": False, "latest_result": None}
    RUN_RESULTS[run_id] = []
    
    background_tasks.add_task(process_local_path_task, run_id, videos, req.influencer, req.platform)
    return {"run_id": run_id, "status": "processing"}

@router.post("/scan-local")
def scan_local_path_route(req: ScanLocalRequest):
    normalized = normalize_local_path(req.path)
    if not os.path.exists(normalized):
        raise HTTPException(status_code=404, detail=f"Path not found: {normalized}")

    if os.path.isfile(normalized):
        if not is_video_file(normalized):
            raise HTTPException(status_code=400, detail="File is not a recognized video format")
        videos = [normalized]
    else:
        videos = find_videos_recursively(normalized)

    if not videos:
        raise HTTPException(status_code=404, detail=f"No video files found in: {normalized}")

    entries = scan_campaign_folder(normalized) if os.path.isdir(normalized) else [{
        "influencer": req.influencer or "unknown",
        "platform": req.platform or "unknown",
        "campaign": os.path.basename(os.path.dirname(normalized)),
        "videos": videos,
        "source": "local",
        "company": "local",
        "brand": "local",
    }]

    if req.influencer:
        for entry in entries:
            entry["influencer"] = req.influencer
    if req.platform:
        for entry in entries:
            entry["platform"] = req.platform

    return {"entries": entries, "total_videos": len(videos), "path": normalized}

@router.post("/run")
def run_pipeline(req: RunRequest):
    # Public local fallback check or RAG check
    try:
        from src.shared.pcloud_rag import pcloud_rag
        tree = pcloud_rag.traverse_all()
        target = [n for n in tree if n["company"] == req.company and n["brand"] == req.brand and n["campaign"] == req.campaign]
        if not target:
            raise HTTPException(status_code=404, detail="No campaign videos found")
            
        run_id = str(uuid.uuid4())
        # Processing local mock RAG
        return {"run_id": run_id, "status": "completed", "processed_videos_count": len(target)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/run-campaign")
async def run_campaign_route(background_tasks: BackgroundTasks, req: CampaignRunRequest):
    run_id = str(uuid.uuid4())
    RUN_PROGRESS[run_id] = {"processed": 0, "total": 0, "done": False, "stop": False, "latest_result": None}
    RUN_RESULTS[run_id] = []
    
    background_tasks.add_task(process_campaign_task, run_id, req.campaign_path)
    return {"run_id": run_id, "status": "processing"}

# ── Batch Runs ────────────────────────────────────────────────────────────────

@router.post("/run-batch")
async def run_batch_route(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    run_id = str(uuid.uuid4())
    RUN_PROGRESS[run_id] = {"processed": 0, "total": 0, "done": False, "stop": False, "status": "initializing"}
    
    # Save input file
    temp_dir = os.path.join(get_temp_dir(), "batch_runs", run_id)
    os.makedirs(temp_dir, exist_ok=True)
    input_path = os.path.join(temp_dir, file.filename)
    
    content = await file.read()
    with open(input_path, "wb") as f:
        f.write(content)
        
    background_tasks.add_task(_process_batch_async, run_id, input_path)
    return {"run_id": run_id, "status": "processing"}

@router.post("/cancel-batch/{run_id}")
def cancel_batch_route(run_id: str):
    if run_id not in RUN_PROGRESS:
        raise HTTPException(status_code=404, detail="Run ID not found")
    RUN_PROGRESS[run_id]["stop"] = True
    return {"status": "cancelling", "run_id": run_id}

# ── Excel Classification Task ─────────────────────────────────────────────────

@router.post("/analyze-classification-task")
async def analyze_classification_task(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    max_rows: int = Form(0),
    run_id: Optional[str] = Form(None),
    retry_auth_failed: bool = Form(True)
):
    from src.ingestion.classification_task import process_classification_task_async
    
    if not run_id:
        run_id = str(uuid.uuid4())
        
    if file:
        temp_dir = os.path.join(get_temp_dir(), "classification_runs", run_id)
        os.makedirs(temp_dir, exist_ok=True)
        input_path = os.path.join(temp_dir, file.filename)
        content = await file.read()
        with open(input_path, "wb") as f:
            f.write(content)
    else:
        input_path = None
        
    background_tasks.add_task(process_classification_task_async, run_id, input_path, max_rows, retry_auth_failed)
    return {"run_id": run_id, "status": "processing"}

@router.get("/classification-task-status/{run_id}")
def get_classification_task_status_route(run_id: str):
    from src.ingestion.classification_task import load_run_progress
    try:
        progress, results = load_run_progress(run_id)
        return {
            "run_id": run_id,
            "progress": progress,
            "results_count": len(results),
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/classification-task-download/{run_id}")
def download_classification_task_results(run_id: str):
    from src.ingestion.classification_task import get_run_dir
    run_dir = get_run_dir(run_id)
    excel_path = os.path.join(run_dir, "Classification_Task_Results.xlsx")
    if os.path.exists(excel_path):
        return FileResponse(excel_path, filename=f"Classification_Results_{run_id}.xlsx")
    raise HTTPException(status_code=404, detail="Excel results not found")

# ── Campaign Compliance Evaluation ────────────────────────────────────────────

@router.post("/analyze-campaign-videos-upload")
async def analyze_campaign_videos_upload(
    background_tasks: BackgroundTasks,
    campaign_brief_file: UploadFile = File(...),
    videos: List[UploadFile] = File(...),
    reference_video: Optional[UploadFile] = File(None),
    brand_aliases_json: Optional[str] = Form(None)
):
    from src.scoring.campaign_evaluation import run_campaign_evaluation_upload
    run_id = str(uuid.uuid4())
    
    # Save uploaded files and execute campaign evaluation
    temp_dir = os.path.join(get_temp_dir(), "campaign_evals", run_id)
    os.makedirs(temp_dir, exist_ok=True)
    
    brief_path = os.path.join(temp_dir, campaign_brief_file.filename)
    with open(brief_path, "wb") as f:
        f.write(await campaign_brief_file.read())
        
    saved_videos = []
    for video in videos:
        video_path = os.path.join(temp_dir, video.filename)
        with open(video_path, "wb") as f:
            f.write(await video.read())
        saved_videos.append(video_path)
        
    ref_video_path = None
    if reference_video:
        ref_video_path = os.path.join(temp_dir, reference_video.filename)
        with open(ref_video_path, "wb") as f:
            f.write(await reference_video.read())
            
    brand_aliases = json.loads(brand_aliases_json) if brand_aliases_json else None
    
    background_tasks.add_task(
        run_campaign_evaluation_upload, 
        run_id, 
        brief_path, 
        saved_videos, 
        ref_video_path, 
        brand_aliases
    )
    
    return {"run_id": run_id, "status": "processing"}

# ── Qwen Vision Analysis ──────────────────────────────────────────────────────

@router.post("/analyze-vision")
async def analyze_vision_route(file: UploadFile = File(...)):
    # Run vision model check (direct frame analysis)
    from src.classifier.interface import classify_video
    temp_dir = os.path.join(get_temp_dir(), "vision_analysis")
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, file.filename)
    with open(temp_path, "wb") as f:
        f.write(await file.read())
        
    try:
        result = classify_video(temp_path)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
