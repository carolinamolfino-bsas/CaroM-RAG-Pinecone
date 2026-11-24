"""Dobles de prueba: Pinecone en memoria y embeddings determinísticos (sin red ni API keys)."""

from __future__ import annotations

import copy
import hashlib
import math
import re
import unicodedata
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from langchain_core.embeddings import Embeddings
from pinecone.exceptions import PineconeApiException

_STOP = set(["el", "la", "los", "las", "un", "una", "de", "del", "al", "a", "en", "y", "o", "que", "se", "con", "por", "para", "es", "como", "mas", "cómo", "qué", "cuál", "sin"])


def _palabras(texto: str) -> list[str]:
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return [p for p in re.findall(r"[a-z0-9_]+", texto) if p not in _STOP and len(p) > 2]


class HashingEmbeddings(Embeddings):
    """Bolsa de palabras "hasheada" y normalizada (determinística, sin red)."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.llamadas = 0

    def _embed(self, texto: str) -> list[float]:
        v = [0.0] * self.dim
        for p in _palabras(texto):
            v[int(hashlib.md5(p.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.llamadas += len(texts)
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _cumple(meta: dict, filtro: dict | None) -> bool:
    if not filtro:
        return True
    for campo, cond in filtro.items():
        esperado = cond.get("$eq") if isinstance(cond, dict) else cond
        if meta.get(campo) != esperado:
            return False
    return True


class FakeIndex:
    """Subconjunto del índice de Pinecone que usan ingest.py, retriever.py y PineconeVectorStore."""

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension
        self.config = SimpleNamespace(host="fake-index.svc.pinecone.io", api_key="fake")
        self.datos: dict[str, dict[str, tuple[list[float], dict]]] = {}
        self.upserts = 0
        self.falla_query: BaseException | None = None

    def upsert(self, vectors: list[dict], namespace: str | None = None, **_: Any) -> None:
        ns = self.datos.setdefault(namespace or "", {})
        for v in vectors:
            if len(v["values"]) != self.dimension:
                raise PineconeApiException(
                    status=400, reason=f"Vector dimension {len(v['values'])} does not match "
                                       f"the dimension of the index {self.dimension}")
            if any(val is None for val in v["metadata"].values()):
                raise PineconeApiException(status=400, reason="Metadata value must not be null")
            ns[v["id"]] = (list(v["values"]), copy.deepcopy(v["metadata"]))
        self.upserts += len(vectors)

    def fetch(self, ids: list[str], namespace: str | None = None, **_: Any) -> SimpleNamespace:
        ns = self.datos.get(namespace or "", {})
        return SimpleNamespace(vectors={
            i: SimpleNamespace(id=i, metadata=copy.deepcopy(ns[i][1])) for i in ids if i in ns})

    def list(self, namespace: str | None = None, prefix: str | None = None,
             **_: Any) -> Iterator[list[str]]:
        ids = sorted(i for i in self.datos.get(namespace or "", {})
                     if prefix is None or i.startswith(prefix))
        for i in range(0, len(ids), 100):
            yield ids[i:i + 100]

    def delete(self, ids: list[str] | None = None, delete_all: bool | None = None,
               namespace: str | None = None, **_: Any) -> dict:
        ns = self.datos.get(namespace or "", {})
        if delete_all:
            ns.clear()
        for i in ids or []:
            ns.pop(i, None)
        return {}

    def query(self, *, vector: list[float], top_k: int, namespace: str | None = None,
              filter: dict | None = None, include_metadata: bool = True, **_: Any) -> dict:
        if self.falla_query is not None:
            raise self.falla_query
        puntajes = []
        for vid, (valores, meta) in self.datos.get(namespace or "", {}).items():
            if _cumple(meta, filter):
                puntajes.append((sum(a * b for a, b in zip(vector, valores, strict=True)), vid, meta))
        puntajes.sort(key=lambda t: (-t[0], t[1]))
        return {"matches": [{"id": vid, "score": s, "metadata": copy.deepcopy(meta)}
                            for s, vid, meta in puntajes[:top_k]]}


class FakePinecone:
    """Cliente de Pinecone falso para setup_index.py."""

    def __init__(self) -> None:
        self.indices: dict[str, SimpleNamespace] = {}
        self.creados: list[dict] = []

    def has_index(self, name: str) -> bool:
        return name in self.indices

    def create_index(self, *, name: str, dimension: int, metric: str, spec: Any,
                     **kwargs: Any) -> None:
        self.creados.append({"name": name, "dimension": dimension, "metric": metric,
                             "spec": spec, **kwargs})
        self.indices[name] = SimpleNamespace(name=name, dimension=dimension, metric=metric,
                                             status=SimpleNamespace(ready=True),
                                             index=FakeIndex(dimension))

    def describe_index(self, name: str) -> SimpleNamespace:
        return self.indices[name]

    def Index(self, name: str) -> FakeIndex:
        return self.indices[name].index
