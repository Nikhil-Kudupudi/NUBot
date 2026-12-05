# NUBot: a RAG chatbot for Northeastern University questions

NUBot answers questions about Northeastern University (Khoury College courses, faculty, co-op and similar) with Retrieval-Augmented Generation. Pages are scraped, chunked, embedded into a FAISS index, and at query time the top matching pages are passed to a Mistral model that answers from that context.

## Team and credits

This is a team project (six contributors in the git history) and this repository is a fork of [udishadc/NUBot](https://github.com/udishadc/NUBot), the upstream project. Contributors seen in `git shortlog`: Nikhil Kudupudi, pjraghuram, udishadc, Arjun Pesaru, Likitha (kukunarapulikitha), and Sai Nikhil Kunapareddy. Credit for the original system belongs to the whole team.

Changes made in this fork on top of the team's work: the retrieval evaluation harness in [`evals/`](evals/README.md), a serving change in `rag_model.py` that keeps one chunk per page (Hit@10 0.913 to 0.935 on the golden set, per `evals/README.md`), corrected MLflow retrieval logging, `.env.example` templates, and making the GitHub Actions workflows manual-only (`workflow_dispatch`).

## Features

- Scraper that collects pages and stores raw JSON in a Google Cloud Storage (GCS) bucket.
- Chunking and embedding (`sentence-transformers/all-MiniLM-L6-v2`) into a FAISS index, uploaded to GCS.
- Flask + Flask-RESTX backend with Swagger UI; a LangGraph pipeline (retrieve then generate) using Mistral (`mistral-tiny-latest`) via LangChain.
- Two frontends: a React chat UI (`frontend1`) and a Streamlit UI (`frontend`).
- MLflow tracking of retrieval and generation (latency, token counts, retrieved URLs); `langfair` is imported by the backend.
- Retrieval evaluation harness with a 54-question golden set and unit tests (see [`evals/README.md`](evals/README.md)).
- Orchestration of the scrape-and-index pipeline with Prefect (and an older Airflow DAG).
- DVC configuration for versioning the FAISS index (`services/backend/faiss_index.dvc`), Dockerfiles per service, and GitHub Actions workflows.

## Architecture

```mermaid
flowchart LR
    S[Scraper] --> R[(GCS raw JSON)]
    R --> C[Chunk + embed<br/>MiniLM, FAISS]
    C --> I[(GCS FAISS index)]
    U[React / Streamlit UI] -->|POST /NuBot| B[Flask backend]
    I -->|downloaded at startup| B
    B --> L[Mistral API]
    B -.-> M[MLflow]
```

The scrape and chunk steps are wired together as a Prefect flow (`prefectWorkflows/scraper_flow.py`, scheduled in `prefect.yaml` for Saturdays 09:00 UTC on a Cloud Run work pool). `airflow/` holds an earlier Airflow DAG for the same job; the previous README recommended Prefect over Airflow.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3, JavaScript |
| Retrieval | LangChain, FAISS (`faiss-cpu`), Hugging Face sentence-transformers |
| LLM | Mistral AI (`mistral-tiny-latest`) through LangChain, LangGraph |
| Backend | Flask, Flask-RESTX, Flask-CORS, gunicorn |
| Frontend | React (`react-scripts`), Streamlit |
| Pipelines | Prefect, Airflow (Docker Compose) |
| MLOps | MLflow, DVC (GCS remote), Docker, GitHub Actions, CodeQL |
| Cloud | Google Cloud Storage; Cloud Run in the workflow and Prefect configs |

## Project structure

```
services/
  backend/       Flask API, scraper, chunking, RAG pipeline (src/dataflow), Dockerfile
  frontend/      Streamlit app
  frontend1/     React app
prefectWorkflows/  Prefect scrape + chunk flow, prefect.yaml, Dockerfile
airflow/           Airflow DAG and docker-compose
evals/             Retrieval evaluation harness, golden questions, tests
tests/             unittest tests for the scraper flow and preprocessing
.github/workflows/ Docker image builds, CodeQL, Prefect deploy, RAG evals (manual-only)
.dvc/              DVC configuration
```

## Setup and run

The backend needs a Mistral API key and read access to a GCS bucket that holds the FAISS index; it will not start without them (it prompts for the Mistral key and creates a GCS client on import).

1. Copy `services/backend/.env.example` to `services/backend/.env` and fill in the values (names listed below).
2. Backend:
   ```sh
   cd services/backend
   pip install -r requirements.txt
   python main.py        # serves on PORT (default 8080); Swagger UI at /
   ```
   `runscripts.sh` shows the Docker entrypoint sequence (scrape, chunk, then run the API).
3. React frontend:
   ```sh
   cd services/frontend1
   npm install && npm start
   ```
   It posts to `REACT_APP_API_URL`, defaulting to `http://localhost:8080/NuBot`.
4. Streamlit frontend (alternative): `cd services/frontend && pip install -r requirements.txt && streamlit run app.py` with `API_URL` set.
5. Pipeline: `cd prefectWorkflows && pip install -r requirements.txt && python scraper_flow.py` (needs the GCS and scraper settings below). Airflow: see `airflow/docker-compose.yaml`.

### Evaluation and tests

```sh
python -m evals.harness.run --k 10     # retrieval metrics; no API key or GCS needed
python -m pytest evals/tests -q        # harness unit tests
python -m unittest tests.test_scraper_flow
python -m unittest tests.test_preprocess_data
```

## Configuration (environment variable names only)

`MISTRAL_API_KEY`, `MLFLOW_TRACKING_URI`, `BUCKET_NAME`, `FAISS_INDEX_FOLDER`, `RAW_DATA_FOLDER`, `GOOGLE_APPLICATION_CREDENTIALS`, `PORT`, `API_URL`, `REACT_APP_API_URL`, `PREFECT_API_KEY`, `PREFECT_API_URL`, `BASE_URL`, `URLS_LIST`, `MAX_DEPTH`, `CONCURRENT_REQUESTS`, `DATA_FOLDER`, `AIRFLOW_UID`. See the `.env.example` files in each service for which service uses which. Never commit real values.

## Known limitations and next steps

- The earlier Ollama instructions were removed: the code calls the Mistral API, not a local Ollama model.
- The backend depends on cloud resources (GCS bucket, Mistral key, MLflow server) and has no offline mode.
- Prefect and Airflow both exist for the same pipeline; Airflow is the older path.
- 53% of the FAISS index is duplicate text (see `evals/README.md`); deduplicating and re-embedding is the identified next improvement.
- Generation faithfulness and refusal behavior are not evaluated.
- Test coverage is thin: three test files under `tests/` plus the `evals/` suite.
- `logs/server.log` is committed to the repository.
- All GitHub Actions workflows are manual-only; trigger them from the Actions tab.
