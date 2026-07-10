from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

CHUNKS_FILE = PROCESSED_DATA_DIR / "document_chunks.jsonl"

COLLECTION_NAME = "production_rag_app"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

LLM_MODEL_NAME = "qwen3:8b"
LLM_TEMPERATURE = 0.1
LLM_MAX_OUTPUT_TOKENS = 600

OLLAMA_HOST = "http://localhost:11434"

MAX_CONTEXT_CHARACTERS = 14_000


CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

EMBEDDING_BATCH_SIZE = 32
QDRANT_UPSERT_BATCH_SIZE = 100

RETRIEVAL_CANDIDATE_COUNT = 20
FINAL_CONTEXT_COUNT = 5

RERANKER_RELEVANCE_THRESHOLD = 2.0
MIN_RELEVANT_CHUNKS = 1

ABSTENTION_MESSAGE = (
    "I could not find enough information in the provided documents."
)

EVALUATION_DIR = DATA_DIR / "evaluation"

RAG_EVALUATION_FILE = (
    EVALUATION_DIR / "rag_evaluation.jsonl"
)

RAG_EVALUATION_RESULTS_FILE = (
    EVALUATION_DIR / "rag_evaluation_results.jsonl"
)

def create_data_directories() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)