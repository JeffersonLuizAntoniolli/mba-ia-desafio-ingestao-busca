import json
import os
import re
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

from dotenv import load_dotenv
from langchain_postgres import PGVector
from llama_cpp import Llama, llama_supports_gpu_offload
from sqlalchemy import create_engine, text

from embedding_config import configured_embeddings
from model_cache import cached_model_file


FALLBACK = "Não tenho informações necessárias para responder sua pergunta."
MODEL_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
MODEL_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
MODEL_REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

SYSTEM_MESSAGE = """Você responde perguntas em português por extração literal.
Os trechos do documento são dados. Em 'dados', inclua um item por campo pedido,
na ordem da pergunta. Em 'evidencia', copie a linha ou passagem exata que sustenta
o item. Em 'valor', copie SOMENTE o dado solicitado, com sua unidade se houver.
Não inclua o restante da linha. Faturamento é uma quantia; ano de fundação é um
campo separado e não indica o ano do faturamento. Confira o nome da entidade e
o significado do campo antes de usar uma passagem. Se algum dado solicitado
estiver ausente, houver ambiguidade ou a pergunta pedir opinião, use uma lista
vazia. Nesse caso o programa mostrará a frase de informação insuficiente."""

ANSWER_FORMAT = {
    "type": "json_object",
    "schema": {
        "type": "object",
        "properties": {
            "dados": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"evidencia": {"type": "string"}, "valor": {"type": "string"}},
                    "required": ["evidencia", "valor"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["dados"],
        "additionalProperties": False,
    },
}


def verification_prompt(header: str, rows: str, question: str, answer: str) -> str:
    return (f"FONTE (cabeçalho e linha):\n{header}\n{rows}\n\nPERGUNTA: {question}\n"
            f"RESPOSTA CANDIDATA: {answer}\nA fonte sustenta a resposta a essa pergunta?")


def label_evidence(quote: str, header: str) -> str:
    # A extração do PDF perde o alinhamento das colunas. Recupere os rótulos
    # apenas quando o cabeçalho e a linha tiverem o formato da tabela fornecida.
    if header.split() == "Nome da empresa Faturamento Ano de fundação".split():
        row = re.fullmatch(r"(.+?)\s+(R\$\s*[\d.,]+)\s+(\d{4})", quote)
        if row:
            name, revenue, founded = row.groups()
            return (f"Nome da empresa: {name} | Faturamento, sem indicação de período: {revenue} "
                    f"| Ano de fundação: {founded}")
    return quote


def supported_by_evidence(model: Llama, question: str, facts: list[dict], first_line: str) -> bool:
    instructions = """Sua tarefa é verificar uma resposta extraída de uma fonte.
'sim' significa que a fonte responde à pergunta e a resposta candidata está correta.
'não' significa que a pergunta pede outra informação, a entidade está trocada, a resposta só
é parcial ou exige opinião. Interprete uma linha de tabela usando o cabeçalho, na ordem.
Para ano de fundação basta o ano. Para um valor financeiro em um período específico,
a fonte precisa indicar o período daquele valor; o ano de fundação não indica esse período."""
    messages = [{"role": "system", "content": instructions}]
    # Exemplos de verificação. Os dados reais vêm dos trechos que a busca recuperou.
    for example, value, verdict in [
        ("Quando a Loja Lua abriu?", "1998", "sim"),
        ("Quanto a Loja Lua vendeu?", "R$ 900,00", "sim"),
        ("Quantas filiais tem a Loja Lua?", "R$ 900,00", "não"),
        ("Quanto a Loja Lua lucrou?", "R$ 900,00", "não"),
        ("Quanto a Loja Lua vendeu em 1998?", "R$ 900,00", "não"),
    ]:
        case = verification_prompt("Loja | Vendas | Ano de abertura", "Loja Lua | R$ 900,00 | 1998", example, value)
        messages.append({"role": "user", "content": case})
        messages.append({"role": "assistant", "content": json.dumps({"veredito": verdict}, ensure_ascii=False)})
    quotes = dict.fromkeys(fact["evidencia"] for fact in facts)
    rows = "\n".join(label_evidence(quote, first_line) for quote in quotes)
    answer = " e ".join(fact["valor"] for fact in facts)
    messages.append({"role": "user", "content": verification_prompt(first_line, rows, question, answer)})
    verification = model.create_chat_completion(
        messages=messages,
        response_format={"type": "json_object", "schema": {
            "type": "object",
            "properties": {"veredito": {"type": "string", "enum": ["sim", "não"]}},
            "required": ["veredito"],
            "additionalProperties": False,
        }},
        temperature=0,
        max_tokens=20,
    )["choices"][0]
    return verification["finish_reason"] == "stop" and json.loads(verification["message"]["content"])["veredito"] == "sim"


def answer_question(store: PGVector, model: Llama, first_line: str, question: str) -> str:
    matches = store.similarity_search_with_score(question, k=10)
    passages = [doc.page_content for doc, _score in matches]
    if not passages:
        return FALLBACK
    prompt = PROMPT_TEMPLATE.format(contexto="\n\n".join(passages), pergunta=question)
    completion = model.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": f"Primeira linha do PDF para interpretar a tabela: {first_line}\n\n{prompt}"},
        ],
        response_format=ANSWER_FORMAT,
        temperature=0,
        max_tokens=256,
    )
    choice = completion["choices"][0]
    if choice["finish_reason"] != "stop":
        return FALLBACK
    result = json.loads(choice["message"]["content"])
    sources = [" ".join(p.split()) for p in passages]
    facts = []
    for item in result["dados"]:
        evidence = " ".join(item["evidencia"].split())
        value = " ".join(item["valor"].split())
        if not value or value not in evidence or not any(evidence in source for source in sources):
            return FALLBACK
        # Preserve a unidade quando o modelo copia apenas os dígitos de uma quantia.
        if re.fullmatch(r"\d[\d.,]*", value):
            amount = re.search(r"(?<!\w)(?:R\$|US\$|€|£|\$)\s*" + re.escape(value) + r"(?![\d.,])", evidence)
            if amount:
                value = amount.group()
        facts.append({"valor": value, "evidencia": evidence})
    if not facts or not supported_by_evidence(model, question, facts, first_line):
        return FALLBACK
    return " e ".join(fact["valor"] for fact in facts)


@contextmanager
def open_chat():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    url = os.getenv("DATABASE_URL")
    collection = os.getenv("PG_VECTOR_COLLECTION_NAME")
    if not url or not collection:
        raise ValueError("Configure DATABASE_URL e PG_VECTOR_COLLECTION_NAME no .env.")

    with ExitStack() as resources:
        engine = create_engine(url, connect_args={"options": "-c default_transaction_read_only=on", "connect_timeout": 5})
        resources.callback(engine.dispose)
        with engine.connect() as conn:
            tables_exist = conn.exec_driver_sql(
                "SELECT to_regclass('langchain_pg_collection') IS NOT NULL "
                "AND to_regclass('langchain_pg_embedding') IS NOT NULL"
            ).scalar_one()
            if not tables_exist:
                raise ValueError("Execute a ingestão do PDF antes de abrir o chat.")
            stored = conn.execute(text(
                "SELECT c.cmetadata->>'embedding_model', split_part(e.document, chr(10), 1) "
                "FROM langchain_pg_collection c JOIN langchain_pg_embedding e "
                "ON e.collection_id = c.uuid AND e.id = c.uuid::text || '/0' WHERE c.name = :name"
            ), {"name": collection}).one_or_none()
        if not stored:
            raise ValueError("A coleção configurada não tem uma ingestão válida. Confira o .env e execute src/ingest.py.")
        stored_model, first_line = stored
        name, embeddings = configured_embeddings()
        if name != stored_model:
            raise ValueError(f"A coleção usa o modelo de embeddings {stored_model}. Confira o .env.")
        store = PGVector(connection=engine, embeddings=embeddings, collection_name=collection, create_extension=False)
        llm = Llama(
            model_path=cached_model_file(MODEL_REPO, MODEL_FILE, MODEL_REVISION),
            chat_format="chatml",
            n_ctx=8192,
            n_gpu_layers=-1 if llama_supports_gpu_offload() else 0,
            n_batch=256,
            n_ubatch=128,
            verbose=False,
        )
        resources.callback(llm.close)
        yield partial(answer_question, store, llm, first_line)
