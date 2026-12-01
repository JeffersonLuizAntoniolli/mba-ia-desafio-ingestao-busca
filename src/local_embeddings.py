import numpy as np
import onnxruntime as ort
from langchain_core.embeddings import Embeddings
from tokenizers import Tokenizer
from model_cache import cached_model_file


MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
BATCH_SIZE = 8


class E5LocalEmbeddings(Embeddings):
    """Gera vetores para busca semântica com o E5 multilíngue em CPU."""

    def __init__(self) -> None:
        self._tokenizer = Tokenizer.from_file(cached_model_file(MODEL_ID, "tokenizer.json", MODEL_REVISION))
        self._tokenizer.enable_truncation(max_length=512)
        pad_id = self._tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise ValueError("O tokenizador do modelo não contém o token <pad>.")
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")

        self._session = ort.InferenceSession(
            cached_model_file(MODEL_ID, "onnx/model.onnx", MODEL_REVISION), providers=["CPUExecutionProvider"]
        )
        self._uses_type_ids = any(item.name == "token_type_ids" for item in self._session.get_inputs())

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        encodings = self._tokenizer.encode_batch(texts)
        attention_mask = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": attention_mask,
        }
        if self._uses_type_ids:
            inputs["token_type_ids"] = np.asarray([item.type_ids for item in encodings], dtype=np.int64)

        hidden_states = self._session.run(["last_hidden_state"], inputs)[0]
        mask = attention_mask[:, :, None].astype(np.float32)
        means = (hidden_states * mask).sum(axis=1) / mask.sum(axis=1)
        norms = np.linalg.norm(means, axis=1, keepdims=True)
        return (means / np.maximum(norms, 1e-12)).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = ["passage: " + text for text in texts[start : start + BATCH_SIZE]]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch(["query: " + text])[0]
