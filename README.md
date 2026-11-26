# Healthcare AI Assessment

A healthcare-focused AI application built with **Python**, **FastAPI**,
and machine learning. The project combines a diabetes-risk
classification demonstration with a Retrieval-Augmented Generation (RAG)
pipeline for answering questions from supplied healthcare education
documents.

> **Disclaimer:** This is an educational software engineering
> demonstration. It is not a medical device and must not be used for
> diagnosis, treatment decisions, or individual medical advice. Model
> outputs and sample content are not clinically validated.

## Project Features

### 1. Diabetes Risk Prediction

-   Trains classification models using the Pima Indians Diabetes
    dataset.
-   Uses scikit-learn pipelines for preprocessing and model training.
-   Handles zero values treated as missing in selected measurement
    columns.
-   Compares Logistic Regression and Random Forest.
-   Saves the trained Random Forest model for API inference.
-   Exposes prediction through FastAPI with Pydantic request validation.

**Recorded demonstration results**

  Model                   Accuracy   Precision   Recall   F1-score
  --------------------- ---------- ----------- -------- ----------
  Logistic Regression        0.708       0.600    0.500      0.545
  Random Forest              0.734       0.638    0.556      0.594

These metrics come from the project's current train/test split. They are
demonstration results, not evidence of clinical performance.

### 2. Retrieval-Augmented Generation (RAG)

The RAG component retrieves relevant passages from local PDF and TXT
documents and uses an LLM to formulate a response grounded in those
passages.

Pipeline:

1.  Load PDF and TXT documents.
2.  Split documents into overlapping text chunks.
3.  Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
4.  Store and search embeddings with FAISS.
5.  Filter retrieved chunks using an experimental distance threshold.
6.  Rerank candidate chunks with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
7.  Select the highest-ranked chunks as context for the LLM.
8.  Return an answer with source passages.

The current demonstration corpus includes `diabetes_guidelines.txt`.
Retrieval evaluation uses a small sample dataset and should not be
interpreted as a general measure of RAG quality.

### 3. Cross-Encoder Reranking

The application uses two-stage retrieval:

-   **First stage:** FAISS retrieves semantically similar candidate
    chunks using vector embeddings.
-   **Second stage:** A cross-encoder scores each question--chunk pair
    and reorders candidates by relevance.

Cross-encoder scores are ranking scores, not calibrated probabilities.
The current document collection is small; a larger and independently
labelled evaluation set is needed to measure retrieval improvements.

### 4. REST API

  Method   Endpoint            Purpose
  -------- ------------------- --------------------------------------
  GET      `/health`           Health check
  POST     `/api/v1/predict`   Diabetes-risk classification
  POST     `/api/v1/ask`       Document-grounded question answering

Interactive API documentation is available at `/docs` when the
application is running.

## Technology Stack

-   **Language:** Python
-   **API:** FastAPI, Uvicorn, Pydantic
-   **Data processing:** Pandas, NumPy
-   **Machine learning:** scikit-learn, Joblib
-   **Embeddings:** Sentence Transformers, Hugging Face
-   **Vector search:** FAISS
-   **Reranking:** Sentence Transformers CrossEncoder
-   **LLM integration:** LangChain, `langchain-openai`, GPT-4o-mini
-   **Document processing:** LangChain text splitters, PyPDF
-   **Testing:** Pytest, HTTPX

## Project Structure

``` text
healthcare-ai-assessment/
├── app/
│   ├── api/
│   │   └── routes.py
│   ├── core/
│   │   └── config.py
│   ├── schemas/
│   │   ├── prediction.py
│   │   └── question.py
│   ├── services/
│   │   ├── prediction_service.py
│   │   ├── rag_service.py
│   │   └── reranker_service.py
│   └── main.py
├── data/
│   └── documents/
├── ml/
│   ├── models/
│   └── train.py
├── scripts/
├── tests/
├── .env.example
├── .gitignore
└── requirements.txt
```

Generated datasets, model files, vector indexes, and local environment
files may be excluded from Git and should be created locally as
described below.

## Setup and Installation

### Prerequisites

-   Python 3.12
-   Git
-   An OpenAI API key with API billing enabled for LLM answer generation

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR_USERNAME/healthcare-ai-assessment.git
cd healthcare-ai-assessment
```

Replace `YOUR_USERNAME` with the GitHub account that owns the
repository.

### 2. Create and activate a virtual environment

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

``` env
OPENAI_API_KEY=your_openai_api_key
```

Do not commit `.env` or expose API keys in source code, screenshots,
logs, or Git history. ChatGPT subscriptions and OpenAI API billing are
separate.

### 5. Prepare the machine-learning model

Place the diabetes dataset at `data/diabetes.csv` in the format expected
by `ml/train.py`, then run:

``` bash
python -m ml.train
```

The training script creates the model under `ml/models/`. If the dataset
and model files are excluded from Git, generate them locally before
starting the application.

### 6. Ingest RAG documents

Place supported `.txt` or `.pdf` files in `data/documents/`, then run:

``` bash
python -m scripts.ingest_documents
```

This creates the local FAISS vector store under `data/vector_store/`.
The embedding model and cross-encoder may need to be downloaded from
Hugging Face on first use.

### 7. Start the API

``` bash
python -m uvicorn app.main:app --reload
```

Open:

-   API documentation: `http://127.0.0.1:8000/docs`
-   Health endpoint: `http://127.0.0.1:8000/health`

## API Examples

### Diabetes prediction

`POST /api/v1/predict`

Example request:

``` json
{
  "pregnancies": 2,
  "glucose": 120,
  "blood_pressure": 70,
  "skin_thickness": 20,
  "insulin": 79,
  "bmi": 28.5,
  "diabetes_pedigree_function": 0.5,
  "age": 35
}
```

The endpoint returns the prediction and response fields defined by the
API schema. This is model inference for demonstration, not a clinical
assessment.

### RAG question answering

`POST /api/v1/ask`

Example request:

``` json
{
  "question": "How can physical activity help reduce diabetes risk?"
}
```

The response contains an answer and source information from retrieved
document chunks. LLM generation requires a working OpenAI API key and
available API credits. Retrieval and reranking can be tested
independently of LLM generation.

## Testing

Run automated tests:

``` bash
python -m pytest -v
```

Run the retrieval and reranking scripts available in the project:

``` bash
python -m scripts.test_retrieval
python -m scripts.evaluate_retrieval
python -m scripts.evaluate_retrieval_metrics
python -m scripts.test_reranker
```

These scripts may depend on local datasets, ingested documents,
generated model files, and downloaded Hugging Face models.

## Current Limitations and Future Improvements

-   Expand the document collection and create a larger, independently
    labelled retrieval evaluation dataset.
-   Compare retrieval metrics before and after reranking using the same
    evaluation queries.
-   Calibrate retrieval thresholds using validation data rather than
    treating the current threshold as universal.
-   Evaluate classification with cross-validation, calibration,
    threshold analysis, and appropriate clinical validation data.
-   Add structured experiment tracking and model versioning.
-   Improve observability, error handling, and deployment configuration.
-   Add authentication and authorization before exposing the API beyond
    a local demonstration.

## License

No license has been specified yet. All rights and reuse permissions
remain with the respective content owners unless a license is added to
this repository.
