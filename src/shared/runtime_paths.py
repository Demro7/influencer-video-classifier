import os
import shutil
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Base project directory (workspace root on M:)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Resolve directories from environment variables or defaults
RUNTIME_OUTPUT_DIR = os.getenv("RUNTIME_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "output"))
RUNTIME_TEMP_DIR = os.getenv("RUNTIME_TEMP_DIR", os.path.join(PROJECT_ROOT, "temp"))
RUNTIME_CLASSIFICATION_RUNS_DIR = os.getenv("RUNTIME_CLASSIFICATION_RUNS_DIR", os.path.join(PROJECT_ROOT, "classification_runs"))

# Model env vars
MODEL_DIR_YOLO = os.getenv("MODEL_DIR_YOLO", os.path.join(PROJECT_ROOT, "models"))
MODEL_DIR_PANN = os.getenv("MODEL_DIR_PANN", os.path.join(PROJECT_ROOT, "audio", "models"))
YUNET_MODEL_PATH = os.getenv("YUNET_MODEL_PATH", os.path.join(PROJECT_ROOT, "models", "face_detection_yunet_2023mar.onnx"))

def get_output_dir() -> str:
    os.makedirs(RUNTIME_OUTPUT_DIR, exist_ok=True)
    return RUNTIME_OUTPUT_DIR

def get_temp_dir() -> str:
    os.makedirs(RUNTIME_TEMP_DIR, exist_ok=True)
    return RUNTIME_TEMP_DIR

def get_classification_runs_dir() -> str:
    os.makedirs(RUNTIME_CLASSIFICATION_RUNS_DIR, exist_ok=True)
    return RUNTIME_CLASSIFICATION_RUNS_DIR

def get_yolo_model_path() -> str:
    # If MODEL_DIR_YOLO contains model.pt, return that path.
    # Otherwise, fallback to the network drive path.
    yolo_local = os.path.join(MODEL_DIR_YOLO, "model.pt")
    if os.path.exists(yolo_local):
        return yolo_local
    return os.path.join(PROJECT_ROOT, "models", "model.pt")

def get_pann_model_path() -> str:
    # If MODEL_DIR_PANN contains CNN14_16k.pth, return that path.
    # Otherwise, fallback to the network drive path.
    pann_local = os.path.join(MODEL_DIR_PANN, "CNN14_16k.pth")
    if os.path.exists(pann_local):
        return pann_local
    return os.path.join(PROJECT_ROOT, "audio", "models", "CNN14_16k.pth")

def get_yunet_model_path() -> str:
    # If YUNET_MODEL_PATH exists, return it.
    # Otherwise, fallback to the network drive path.
    if YUNET_MODEL_PATH and os.path.exists(YUNET_MODEL_PATH):
        return YUNET_MODEL_PATH
    return os.path.join(PROJECT_ROOT, "models", "face_detection_yunet_2023mar.onnx")

def ensure_local_models_available() -> dict:
    # 1. create target local models directory if defined
    # Copy missing model files safely from original locations
    target_models_dir = os.getenv("MODEL_DIR_YOLO")
    if not target_models_dir:
        target_models_dir = os.path.join(PROJECT_ROOT, "models")
        
    try:
        os.makedirs(target_models_dir, exist_ok=True)
    except Exception as e:
        logger.warning("Failed to create local model directory '%s': %s", target_models_dir, e)
        
    files_to_copy = [
        (os.path.join("models", "model.pt"), "model.pt"),
        (os.path.join("audio", "models", "CNN14_16k.pth"), "CNN14_16k.pth"),
        (os.path.join("models", "face_detection_yunet_2023mar.onnx"), "face_detection_yunet_2023mar.onnx")
    ]
    
    for rel_src, filename in files_to_copy:
        src_path = os.path.join(PROJECT_ROOT, rel_src)
        dest_path = os.path.join(target_models_dir, filename)
        
        if os.path.exists(src_path):
            if not os.path.exists(dest_path):
                try:
                    logger.info("Auto-copying model file to local storage: %s -> %s", src_path, dest_path)
                    shutil.copy2(src_path, dest_path)
                    logger.info("Successfully copied model to %s", dest_path)
                except Exception as e:
                    logger.warning("Failed to copy model %s to local storage: %s. Continuing with fallback paths.", filename, e)
        else:
            logger.warning("Source model file not found on M: %s", src_path)
            
    # Determine which paths are selected
    active_yolo = get_yolo_model_path()
    active_pann = get_pann_model_path()
    active_yunet = get_yunet_model_path()
    
    # Check if all files exist locally to print source
    source_str = "local"
    # If any active path starts with PROJECT_ROOT (M:), we consider it fallback (or at least partially fallback)
    if (active_yolo.startswith(PROJECT_ROOT) or 
        active_pann.startswith(PROJECT_ROOT) or 
        active_yunet.startswith(PROJECT_ROOT)):
        source_str = "fallback"
        
    log_line = f"AI_MODEL_PATHS face_model={active_yolo} audio_cnn14={active_pann} yunet={active_yunet} source={source_str}"
    print(log_line)
    logger.info(log_line)
    
    return {
        "face_model": active_yolo,
        "audio_cnn14": active_pann,
        "yunet": active_yunet,
        "source": source_str
    }

def log_runtime_paths():
    out = get_output_dir()
    tmp = get_temp_dir()
    runs = get_classification_runs_dir()
    log_line = (
        f"--- ACTIVE RUNTIME PATHS ---\n"
        f"RUNTIME_OUTPUT_DIR: {out}\n"
        f"RUNTIME_TEMP_DIR: {tmp}\n"
        f"RUNTIME_CLASSIFICATION_RUNS_DIR: {runs}\n"
        f"----------------------------"
    )
    print(log_line)
    logger.info(log_line)
