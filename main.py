"""FastAPI application entrypoint for ArokiyaDoss Hospital Patient Care Systems."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import Settings, settings
from backend.database import HospitalDatabase
from backend.memory_service import MemoryService
from backend.rag_engine import HospitalRAGEngine
from backend.routes import chat, hospital
from backend.seed_data import seed_hospital_database


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application with initialized DB and RAG index."""
    cfg = custom_settings or settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = HospitalDatabase(cfg.db_path)
        seed_hospital_database(db)
        memory_service = MemoryService(db)
        rag_engine = HospitalRAGEngine(db=db, memory_service=memory_service, settings=cfg)
        rag_engine.build_index()

        app.state.settings = cfg
        app.state.db = db
        app.state.memory_service = memory_service
        app.state.rag_engine = rag_engine
        yield

    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description="AI-powered Hospital Assistance Portal with RAG Chatbot and Persistent Memory",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(hospital.router)
    app.include_router(chat.router)

    frontend_dir = Path(cfg.frontend_dir)
    if frontend_dir.exists():
        images_dir = frontend_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        app.mount("/images", StaticFiles(directory=str(images_dir)), name="images")
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host=settings.host, port=settings.port, reload=False)
