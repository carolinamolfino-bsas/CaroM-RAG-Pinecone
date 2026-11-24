"""Recuperador híbrido: BM25 (léxico) + Pinecone (vectorial), fusionados con EnsembleRetriever.

    python retriever.py "¿Cómo devuelvo un error 404?"
    python retriever.py "CORSMiddleware allow_origins" --modo bm25
    python retriever.py "validar un parámetro" --categoria parametros

Por qué híbrido: la búsqueda vectorial entiende paráfrasis ("ejecutar algo
después de responder" ≈ BackgroundTasks), pero puede fallar con nombres
exactos como `response_model_exclude_unset`. BM25 hace lo contrario. El
EnsembleRetriever combina los dos rankings con Reciprocal Rank Fusion ponderado.

Cadena de recuperación (ver RAGSystem.__init__ y RAGSystem.buscar):

    pregunta ─┬─► BM25Retriever        (corpus leído desde Pinecone)  ─┐
              └─► Pinecone (similitud) (embedding de la pregunta)     ─┴─► EnsembleRetriever (RRF) ─► top-5
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import sys
import unicodedata
from collections.abc import Iterator
from enum import StrEnum
from typing import Any

from dotenv import load_dotenv
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_pinecone import PineconeVectorStore
from pydantic import BaseModel, Field, ValidationError

from config import MissingAPIKeyError, Settings, build_embeddings
from errores import (
    ERRORES_DE_SERVICIO,
    EmbeddingMismatchError,
    IndiceVacioError,
    RAGError,
    ServicioError,
)

logger = logging.getLogger("rag")


class Modo(StrEnum):
    HIBRIDO = "hibrido"
    BM25 = "bm25"
    VECTORIAL = "vectorial"


# --------------------------------------------------------------------------- BM25 en español

_STOPWORDS = set(["a", "al", "algo", "algun", "alguna", "como", "con", "cual", "cuales", "cuando", "de", "del", "desde", "donde", "e", "el", "ella", "ellos", "en", "entre", "es", "esa", "ese", "eso", "esta", "este", "esto", "estos", "fue", "ha", "hay", "la", "las", "le", "les", "lo", "los", "mas", "me", "mi", "mis", "muy", "no", "nos", "o", "para", "pero", "por", "que", "se", "sea", "ser", "si", "sin", "sobre", "su", "sus", "tambien", "te", "tu", "un", "una", "uno", "unos", "unas", "y", "ya", "yo", "puedo", "puedes", "como", "hago", "hacer", "cuál", "qué", "cómo"])
_PALABRA = re.compile(r"[a-z0-9_]+")


def tokenizar(texto: str) -> list[str]:
    """Minúsculas, sin tildes, conserva identificadores como response_model o HTTPException.

    Además parte los identificadores en sus piezas (response_model -> response, model),
    para que "modelo de response" también encuentre `response_model`.
    """
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    tokens: list[str] = []
    for palabra in _PALABRA.findall(texto):
        if palabra in _STOPWORDS or len(palabra) < 2:
            continue
        tokens.append(palabra)
        if "_" in palabra:
            tokens.extend(p for p in palabra.split("_") if len(p) > 1)
    return tokens


# --------------------------------------------------------------------------- corpus desde Pinecone

def _lotes(items: list[str], tamano: int) -> Iterator[list[str]]:
    for i in range(0, len(items), tamano):
        yield items[i:i + tamano]


def cargar_corpus(index: Any, namespace: str, text_key: str = "text") -> list[Document]:
    """Lee todos los fragmentos del namespace (texto incluido en la metadata).

    Así BM25 trabaja exactamente sobre lo mismo que está indexado en Pinecone,
    sin depender de una copia local de los archivos.
    """
    ids: list[str] = []
    for pagina in index.list(namespace=namespace):
        ids.extend(pagina)
    corpus: list[Document] = []
    for lote in _lotes(sorted(ids), 100):
        for vid, vec in index.fetch(ids=lote, namespace=namespace).vectors.items():
            meta = dict(vec.metadata or {})
            texto = meta.pop(text_key, "")
            corpus.append(Document(id=vid, page_content=str(texto), metadata=meta))
    corpus.sort(key=lambda d: d.id or "")
    return corpus


# --------------------------------------------------------------------------- resultados

class Resultado(BaseModel):
    posicion: int
    chunk_id: str
    documento_id: str
    fuente: str
    categoria: str
    seccion: str | None = None
    pagina: int | None = None
    etiquetas: list[str] = Field(default_factory=list)
    rank_bm25: int | None = Field(None, description="Posición en el ranking BM25 (None = no apareció)")
    rank_vectorial: int | None = Field(None, description="Posición en el ranking vectorial")
    extracto: str

    @property
    def origen(self) -> str:
        if self.rank_bm25 and self.rank_vectorial:
            return "ambos"
        return "bm25" if self.rank_bm25 else "vectorial"


class Busqueda(BaseModel):
    """Los tres rankings de una consulta (uno por modo), ya cortados a top_k."""

    pregunta: str
    hibrido: list[Resultado]
    bm25: list[Resultado]
    vectorial: list[Resultado]

    def por_modo(self, modo: Modo) -> list[Resultado]:
        return {Modo.HIBRIDO: self.hibrido, Modo.BM25: self.bm25,
                Modo.VECTORIAL: self.vectorial}[modo]


def _a_resultados(docs: list[Document], k: int, rank_b: dict[str, int],
                  rank_v: dict[str, int]) -> list[Resultado]:
    resultados = []
    for i, d in enumerate(docs[:k], start=1):
        m = d.metadata
        cid = str(m.get("chunk_id", d.id))
        resultados.append(Resultado(
            posicion=i, chunk_id=cid, documento_id=str(m.get("documento_id", "?")),
            fuente=str(m.get("fuente", "?")), categoria=str(m.get("categoria", "?")),
            seccion=m.get("seccion"), pagina=int(m["pagina"]) if "pagina" in m else None,
            etiquetas=list(m.get("etiquetas", [])), rank_bm25=rank_b.get(cid),
            rank_vectorial=rank_v.get(cid), extracto=" ".join(d.page_content.split())[:160],
        ))
    return resultados


def _ranks(docs: list[Document]) -> dict[str, int]:
    return {str(d.metadata.get("chunk_id", d.id)): i for i, d in enumerate(docs, start=1)}


# --------------------------------------------------------------------------- sistema

class RAGSystem:
    """Encapsula el EnsembleRetriever (BM25 + Pinecone) y devuelve el top-5."""

    def __init__(self, settings: Settings, *, index: Any = None,
                 embeddings: Embeddings | None = None) -> None:
        self.settings = settings
        if index is None:
            from setup_index import conectar, verificar_indice

            pc = conectar(settings)
            verificar_indice(pc, settings)
            index = pc.Index(settings.index_name)
        self.index = index
        self.embeddings = embeddings or build_embeddings(settings)

        self.corpus = cargar_corpus(index, settings.namespace)
        if not self.corpus:
            raise IndiceVacioError(
                f"El namespace '{settings.namespace}' del índice '{settings.index_name}' está "
                "vacío. Corré primero: python ingest.py"
            )
        modelos = {d.metadata.get("embedding_id") for d in self.corpus}
        if modelos != {settings.embeddings.embedding_id}:
            raise EmbeddingMismatchError(
                f"Los vectores del índice se crearon con {sorted(map(str, modelos))} y la "
                f"configuración actual usa '{settings.embeddings.embedding_id}'. "
                "Volvé a la configuración original o corré: python ingest.py --rebuild"
            )

        self.vectorstore = PineconeVectorStore(
            index=index, embedding=self.embeddings, text_key="text", namespace=settings.namespace
        )
        self._bm25_por_categoria: dict[str | None, BM25Retriever] = {}
        self.ensemble = self._ensemble(None)
        logger.info("RAGSystem listo: %d fragmentos en '%s'", len(self.corpus), settings.namespace)

    # ---- construcción de los recuperadores

    def _bm25(self, categoria: str | None) -> BM25Retriever:
        if categoria not in self._bm25_por_categoria:
            docs = [d for d in self.corpus if categoria in (None, d.metadata.get("categoria"))]
            if not docs:
                raise RAGError(f"No hay fragmentos con categoria='{categoria}'")
            self._bm25_por_categoria[categoria] = BM25Retriever.from_documents(
                docs, k=self.settings.candidatos, preprocess_func=tokenizar
            )
        return self._bm25_por_categoria[categoria]

    def _vectorial(self, categoria: str | None) -> BaseRetriever:
        search_kwargs: dict[str, Any] = {"k": self.settings.candidatos}
        if categoria:
            search_kwargs["filter"] = {"categoria": {"$eq": categoria}}  # filtro por metadata
        return self.vectorstore.as_retriever(search_kwargs=search_kwargs)

    def _ensemble(self, categoria: str | None) -> EnsembleRetriever:
        peso = self.settings.peso_bm25
        return EnsembleRetriever(
            retrievers=[self._bm25(categoria), self._vectorial(categoria)],
            weights=[peso, 1 - peso],
            id_key="chunk_id",  # deduplica por fragmento, no por texto
        )

    # ---- búsqueda

    def buscar_todos(self, pregunta: str, *, categoria: str | None = None) -> Busqueda:
        """Corre BM25 y Pinecone una sola vez y devuelve los tres rankings (top_k)."""
        if not pregunta or not pregunta.strip():
            raise RAGError("La pregunta está vacía")
        ensemble = self.ensemble if categoria is None else self._ensemble(categoria)
        bm25, vectorial = ensemble.retrievers
        docs_bm25 = bm25.invoke(pregunta)
        try:
            docs_vec = vectorial.invoke(pregunta)
        except ERRORES_DE_SERVICIO as exc:  # sólo errores de Pinecone / embeddings / red
            raise ServicioError("búsqueda vectorial", exc) from exc
        # Misma fusión que EnsembleRetriever.invoke(), reutilizando ambos rankings.
        fusion = ensemble.weighted_reciprocal_rank([docs_bm25, docs_vec])
        k = self.settings.top_k
        rb, rv = _ranks(docs_bm25), _ranks(docs_vec)
        return Busqueda(pregunta=pregunta, hibrido=_a_resultados(fusion, k, rb, rv),
                        bm25=_a_resultados(docs_bm25, k, rb, rv),
                        vectorial=_a_resultados(docs_vec, k, rb, rv))

    def buscar(self, pregunta: str, *, modo: Modo = Modo.HIBRIDO,
               categoria: str | None = None) -> list[Resultado]:
        """Top-k (5 por defecto) combinando resultados léxicos y semánticos."""
        return self.buscar_todos(pregunta, categoria=categoria).por_modo(modo)

    async def abuscar(self, pregunta: str, *, modo: Modo = Modo.HIBRIDO,
                      categoria: str | None = None) -> list[Resultado]:
        """Versión asíncrona: corre la búsqueda en un hilo para no bloquear el event loop."""
        return await asyncio.to_thread(self.buscar, pregunta, modo=modo, categoria=categoria)


# --------------------------------------------------------------------------- CLI

def main() -> int:
    parser = argparse.ArgumentParser(description="Búsqueda híbrida en Pinecone")
    parser.add_argument("pregunta")
    parser.add_argument("--modo", choices=[m.value for m in Modo], default=Modo.HIBRIDO.value)
    parser.add_argument("--categoria", help="Filtrar por categoría (metadata)")
    args = parser.parse_args()
    try:
        sistema = RAGSystem(Settings.from_env())
        resultados = sistema.buscar(args.pregunta, modo=Modo(args.modo), categoria=args.categoria)
    except (ValidationError, MissingAPIKeyError, RAGError) as exc:
        print(f"No se pudo buscar: {exc}")
        return 2
    except ERRORES_DE_SERVICIO as exc:
        print(f"Falló un servicio externo: {type(exc).__name__}: {exc}")
        return 2
    print(f"Top-{len(resultados)} ({args.modo}) para: {args.pregunta}\n")
    for r in resultados:
        pagina = f" · pág. {r.pagina}" if r.pagina else ""
        print(f"{r.posicion}. {r.fuente}{pagina} · {r.seccion} · origen: {r.origen} "
              f"(BM25 #{r.rank_bm25 or '-'}, vectorial #{r.rank_vectorial or '-'})")
        print(f"   {r.extracto}…")
    return 0


if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"),
                        format="%(levelname)-7s %(name)s: %(message)s")
    sys.exit(main())
