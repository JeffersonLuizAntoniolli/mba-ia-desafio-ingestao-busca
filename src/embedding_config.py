import os

from langchain_core.embeddings import Embeddings


def configured_embeddings() -> tuple[str, Embeddings]:
    provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
    if provider == "local":
        from local_embeddings import MODEL_ID, E5LocalEmbeddings

        return MODEL_ID, E5LocalEmbeddings()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        if not (os.getenv("OPENAI_API_KEY") or "").strip():
            raise SystemExit("Preencha OPENAI_API_KEY no .env para usar o provedor openai.")
        model = os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
        return model, OpenAIEmbeddings(model=model, check_embedding_ctx_length=False)
    raise SystemExit("EMBEDDING_PROVIDER deve ser local ou openai.")
