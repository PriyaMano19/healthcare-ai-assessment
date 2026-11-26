import logging

logger = logging.getLogger(__name__)
from fastapi import APIRouter, HTTPException

from app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)
from app.schemas.question import (
    QuestionRequest,
    QuestionResponse
)
from app.services.prediction_service import prediction_service
from app.services.rag_service import rag_service


router = APIRouter(prefix="/api/v1", tags=["Healthcare AI"])


@router.post("/predict", response_model=PredictionResponse)
def predict_diabetes(request: PredictionRequest):
    try:
        result = prediction_service.predict(request.model_dump())

        prediction = result["prediction"]

        return PredictionResponse(
            prediction=prediction,
            risk_level="high" if prediction == 1 else "low",
            model="diabetes_classifier",
            message=(
                "Elevated predicted risk. Clinical assessment is recommended."
                if prediction == 1
                else "The model did not identify elevated risk."
            )
        )

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to process the prediction."
        )


@router.post("/ask", response_model=QuestionResponse)
def ask_healthcare_question(request: QuestionRequest):
    try:
        result = rag_service.generate_answer(request.question)

        return QuestionResponse(
            question=request.question,
            answer=result["answer"],
            sources=result["sources"]
        )

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except Exception as error:
        logger.exception("RAG answer generation failed")
        raise HTTPException(
            status_code=502,
            detail="Unable to generate an answer from the knowledge assistant."
        )