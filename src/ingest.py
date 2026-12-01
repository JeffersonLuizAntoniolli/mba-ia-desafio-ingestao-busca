import argparse
import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from embedding_config import configured_embeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def ingest_pdf(preview=False):
    load_dotenv(PROJECT_ROOT / ".env")
    pdf = PROJECT_ROOT / (os.getenv("PDF_PATH") or "document.pdf")
    if not pdf.is_file():
        raise SystemExit(f"PDF não encontrado: {pdf}")

    pages = PyPDFLoader(str(pdf)).load()
    for page in pages:
        page.metadata["source"] = pdf.name
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise SystemExit("O PDF não contém texto extraível.")
    print(f"{pdf.name}: {len(pages)} páginas, {len(chunks)} trechos.")
    if preview:
        return

    for name in ("DATABASE_URL", "PG_VECTOR_COLLECTION_NAME"):
        if not os.getenv(name):
            raise SystemExit(f"Preencha {name} no .env antes de executar a ingestão.")

    collection_name = os.environ["PG_VECTOR_COLLECTION_NAME"]
    model, embeddings = configured_embeddings()
    signature = {
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "embedding_model": model,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }
    # A coleção identifica uma versão do PDF e do modelo, para manter a busca consistente.
    engine = create_engine(os.environ["DATABASE_URL"])
    try:
        store = PGVector(
            connection=engine,
            embeddings=embeddings,
            collection_name=collection_name,
            collection_metadata=signature,
            create_extension=False,
        )
        with Session(engine) as session:
            collection = store.get_collection(session)
            if collection.cmetadata != signature:
                raise SystemExit("O PDF ou a configuração mudou. Use outra PG_VECTOR_COLLECTION_NAME.")
            collection_id = str(collection.uuid)

        for index, chunk in enumerate(chunks):
            chunk.id = f"{collection_id}/{index}"
        existing = {doc.id for doc in store.get_by_ids([chunk.id for chunk in chunks])}
        pending = [chunk for chunk in chunks if chunk.id not in existing]
        if pending:
            store.add_documents(pending)
        print(f"Coleção {collection_name}: {len(pending)} novos trechos, {len(existing)} já presentes.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexa o PDF no PostgreSQL com pgvector.")
    parser.add_argument("--preview", action="store_true", help="Lê e divide o PDF, sem usar API ou banco.")
    ingest_pdf(preview=parser.parse_args().preview)
