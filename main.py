# 
import logging
from fastapi import FastAPI, HTTPException, status, Depends, Security
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import HTMLResponse, JSONResponse

from app.core import get_settings
from app.schemas import DescriptionRequest, DescriptionResponse
from app.services import generate_description

# Basic logging setup with a more structured format for production
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": "%(message)s"}',
)
logger = logging.getLogger(__name__)

settings = get_settings()
app = FastAPI(
    title=settings.app_title, 
    docs_url="/docs",
    version="1.0.0"
)

# CORS configuration for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def get_api_key(api_key: str = Security(api_key_header)):
    """Simple API Key validation for production."""
    settings = get_settings()
    if not settings.api_key_system:
        return None # Auth disabled
    if api_key == settings.api_key_system:
        return api_key
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Invalid or missing API Key (X-API-Key header required)"
    )

@app.get("/health")
def health_check():
    """Liveness probe for deployment."""
    return {"status": "healthy", "version": "1.0.0"}

@app.post(
    "/api/generate-description", 
    response_model=DescriptionResponse,
    dependencies=[Depends(get_api_key)]
)
def generate_description_endpoint(request: DescriptionRequest) -> DescriptionResponse:
    try:
        return generate_description(request)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, 
            detail=str(exc)
        )
    except Exception:
        logger.exception("Pipeline failed unexpectedly")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal pipeline error.",
        )


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "title": settings.app_title},
    )

