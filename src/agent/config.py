import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    model: str = os.getenv("OLLAMA_MODEL", "qwen3:latest")
    base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    rag_docs_dir: Path = ROOT / os.getenv("RAG_DOCS_DIR", "docs/RAG_Docs")
    chroma_dir: Path = ROOT / os.getenv("CHROMA_DIR", "chroma_db")
    mem0_api_key: str | None = field(default=os.getenv("MEM0_API_KEY") or None, repr=False)
    users_file: Path = ROOT / "data" / "users.json"
    guardrail_log: Path = ROOT / "data" / "guardrail_log.jsonl"
    bedrock_guardrail_id: str | None = os.getenv("BEDROCK_GUARDRAIL_ID") or None
    bedrock_guardrail_version: str = os.getenv("BEDROCK_GUARDRAIL_VERSION", "DRAFT")
    aws_region: str = os.getenv("AWS_REGION", "us-east-2")
    founder_user_id: str | None = os.getenv("FOUNDER_USER_ID") or None
    founder_passphrase_hash: str | None = field(default=os.getenv("FOUNDER_PASSPHRASE_HASH") or None, repr=False)
    max_input_chars: int = int(os.getenv("MAX_INPUT_CHARS", "4000"))
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").lower()  # ollama | bedrock
    bedrock_model_id: str = os.getenv("BEDROCK_MODEL_ID", "")
    doc_relevance_threshold: float = float(os.getenv("DOC_RELEVANCE_THRESHOLD", "0.65"))
    egress_threshold: float = float(os.getenv("EGRESS_THRESHOLD", "0.70"))


settings = Settings()
