import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
QASPER_RAW_DIR = DATA_DIR / "qasper_raw"
QASPER_PROCESSED_DIR = DATA_DIR / "qasper_lightrag"

DOCUMENT_DIR = QASPER_PROCESSED_DIR / "documents"
QUESTION_DIR = QASPER_PROCESSED_DIR / "questions"
META_DIR = QASPER_PROCESSED_DIR / "meta"

STORAGE_DIR = ROOT_DIR / "rag_storage" / "qasper_small"

OUTPUT_DIR = ROOT_DIR / "outputs"
ANSWER_DIR = OUTPUT_DIR / "answers"
EVAL_DIR = OUTPUT_DIR / "eval"
LOG_DIR = OUTPUT_DIR / "logs"

# =========================
# LLM 配置：从 DeepSeek 改为 Ollama + Qwen
# =========================

LLM_PROVIDER = "ollama"

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# 如果你后面想切回 DeepSeek，可以保留这些配置
DEEPSEEK_API_KEY = "sk-ed38f9bab8cf4181a04703b750b7fc38"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

# =========================
# Embedding 配置：先不要改
# =========================

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

# 先小规模跑通，后面再扩大
MAX_PAPERS = 90
MAX_QUESTIONS = 300

QUERY_MODES = ["naive", "local", "global", "hybrid"]