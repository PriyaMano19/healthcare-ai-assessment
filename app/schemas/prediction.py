from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    pregnancies: int = Field(ge=0, le=20)
    glucose: float = Field(gt=0, le=300)
    blood_pressure: float = Field(gt=0, le=200)
    skin_thickness: float = Field(ge=0, le=100)
    insulin: float = Field(ge=0, le=1000)
    bmi: float = Field(gt=0, le=100)
    diabetes_pedigree_function: float = Field(ge=0, le=3)
    age: int = Field(ge=18, le=120)


class PredictionResponse(BaseModel):
    prediction: int
    risk_level: str
    model: str
    message: str