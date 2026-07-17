from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from src.shared.safe_logger import get_safe_logger
from src.shared.runtime_paths import log_runtime_paths, ensure_local_models_available
from src.api.routes import router

logger = get_safe_logger("api")

app = FastAPI(title="Influencer Classification API", version="1.0.0")

# Startup diagnostics & model copy
log_runtime_paths()
ensure_local_models_available()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register all routes
app.include_router(router)

@app.get("/")
def serve_dashboard():
    return FileResponse(
        "dashboard.html",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )
