
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.services.prediction_service import prediction_service
from app.services.rag_service import rag_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    prediction_service.load_model()
    rag_service.load_vector_store()
    yield


app = FastAPI(
    title="Healthcare AI Assessment",
    description="ML prediction and healthcare knowledge assistant",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "Healthcare AI Assessment"
    }
