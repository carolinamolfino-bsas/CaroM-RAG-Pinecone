"""Pipeline de ingesta: data/ (Markdown, PDF, JSON) -> chunks -> embeddings -> Pinecone.

    python ingest.py              # sube sólo lo que cambió (sincroniza el namespace)
    python ingest.py --rebuild    # vacía el namespace y vuelve a subir todo
    python ingest.py --ver-chunks # muestra los fragmentos sin subir nada

Esquema de cada vector en Pinecone ("ingesta inteligente"):
    id:       "<documento_id>#<n>"      (estable: re-ingerir reemplaza, no duplica)
    values:   embedding del fragmento
    metadata: text (el fragmento completo), documento_id, fuente, formato,
              categoria, etiquetas, titulo, seccion, pagina (sólo PDF),
              chunk, tokens, embedding_id y firma (hash del documento + configuración)

El texto viaja en la metadata, así la búsqueda devuelve el contenido sin
consultar otra base de datos, y el recuperador BM25 se arma leyendo el mismo índice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from config import MissingAPIKeyError, Settings, build_embeddings, slug
from errores import ERRORES_DE_SERVICIO, DimensionMismatchError, RAGError

logger = logging.getLogger("rag")

FORMATOS = {".md": "md", ".pdf": "pdf", ".json": "json"}
LOTE_UPSERT = 96  # también es el máximo por pedido de los embeddings alojados en Pinecone

# Separadores (regex) de mayor a menor: encabezados de Markdown, párrafos,
# líneas, oraciones y palabras. Los lookahead/lookbehind cortan sin perder el
# "## " del título ni el punto final de la oración.
SEPARADORES = [r"\n(?=## )", r"\n(?=### )", r"\n(?=#### )", r"\n```\n", r"\n\n", r"\n",
               r"(?<=[.!?:]) ", r" ", r""]
_HEADER = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


# --------------------------------------------------------------------------- tokens

def _aproximado(texto: str) -> int:
    return max(1, len(texto) // 4)


@lru_cache(maxsize=1)
def _tokenizer() -> Callable[[str], int]:
    """tiktoken (cl100k_base); con TOKENIZER=aproximado o sin red, 1 token ≈ 4 caracteres."""
    if os.getenv("TOKENIZER", "tiktoken").lower() == "aproximado":
        return _aproximado
    import tiktoken

    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except (OSError, ValueError) as exc:  # la primera vez descarga la tabla desde internet
        logger.warning("tiktoken no disponible (%s): se aproxima 1 token ≈ 4 caracteres.", exc)
        return _aproximado
    return lambda texto: len(encoding.encode(texto, disallowed_special=()))


def token_length(texto: str) -> int:
    return _tokenizer()(texto)


# --------------------------------------------------------------------------- carga

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def cargar_catalogo(data_dir: Path) -> dict[str, dict[str, Any]]:
    ruta = data_dir / "catalogo.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}


def _metadata_base(path: Path, data_dir: Path, catalogo: dict) -> dict[str, Any]:
    doc_id = slug(path.stem)
    info = catalogo.get(doc_id, {})
    categoria = path.parent.name if path.parent != data_dir else "general"
    return {
        "documento_id": doc_id,
        "fuente": path.relative_to(data_dir).as_posix(),
        "formato": FORMATOS[path.suffix.lower()],
        "categoria": categoria,
        "titulo": info.get("titulo", path.stem),
        "etiquetas": [str(e) for e in info.get("etiquetas", [])] or [categoria],
        "doc_sha": _sha(path),
    }


def _cargar_md(path: Path, meta: dict) -> list[Document]:
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata=meta)]


def _cargar_pdf(path: Path, meta: dict) -> list[Document]:
    from pypdf import PdfReader

    paginas = []
    for numero, pagina in enumerate(PdfReader(path).pages, start=1):
        texto = (pagina.extract_text() or "").strip()
        if texto:
            paginas.append(Document(page_content=texto, metadata={**meta, "pagina": numero}))
    return paginas


def _cargar_json(path: Path, meta: dict) -> list[Document]:
    """JSON con forma {"titulo": ..., "secciones": [{"titulo", "contenido"}, ...]}."""
    datos = json.loads(path.read_text(encoding="utf-8"))
    meta = {**meta, "titulo": datos.get("titulo", meta["titulo"])}
    return [
        Document(page_content=f"## {s['titulo']}\n\n{s['contenido']}",
                 metadata={**meta, "seccion": s["titulo"]})
        for s in datos.get("secciones", []) if s.get("contenido", "").strip()
    ]


CARGADORES: dict[str, Callable[[Path, dict], list[Document]]] = {
    "md": _cargar_md, "pdf": _cargar_pdf, "json": _cargar_json,
}


def cargar_documentos(data_dir: Path) -> list[Document]:
    """Lee data/<categoria>/<archivo>.{md,pdf,json}. Un PDF da una unidad por página."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {data_dir}")
    catalogo = cargar_catalogo(data_dir)
    unidades: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in FORMATOS or path.name == "catalogo.json":
            continue
        meta = _metadata_base(path, data_dir, catalogo)
        unidades.extend(CARGADORES[meta["formato"]](path, meta))
    if not unidades:
        raise FileNotFoundError(f"No hay archivos .md, .pdf o .json en {data_dir}")
    return unidades


# --------------------------------------------------------------------------- chunking

def _seccion_en(texto: str, posicion: int) -> str | None:
    seccion = None
    for m in _HEADER.finditer(texto):
        if m.start() > posicion:
            break
        seccion = m.group(2)
    return seccion


def dividir(unidades: list[Document], chunk_size: int = 600, chunk_overlap: int = 80,
            length_function: Callable[[str], int] = token_length) -> list[Document]:
    """RecursiveCharacterTextSplitter medido en tokens. Ids estables por documento."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=length_function,
        separators=SEPARADORES, is_separator_regex=True, add_start_index=True,
        keep_separator="start",
    )
    contador: dict[str, int] = {}
    chunks: list[Document] = []
    for unidad in unidades:
        for parte in splitter.split_documents([unidad]):
            doc_id = parte.metadata["documento_id"]
            n = contador.get(doc_id, 0)
            contador[doc_id] = n + 1
            seccion = (parte.metadata.get("seccion")
                       or _seccion_en(unidad.page_content, parte.metadata.pop("start_index", 0))
                       or parte.metadata["titulo"])
            parte.metadata.pop("start_index", None)
            parte.metadata.update({"chunk_id": f"{doc_id}#{n}", "chunk": n, "seccion": seccion,
                                   "tokens": length_function(parte.page_content)})
            chunks.append(parte)
    return chunks


# --------------------------------------------------------------------------- Pinecone

def _ids_existentes(index: Any, namespace: str) -> set[str]:
    ids: set[str] = set()
    for pagina in index.list(namespace=namespace):
        ids.update(pagina)
    return ids


def _lotes(items: list[Any], tamano: int) -> Iterator[list[Any]]:
    for i in range(0, len(items), tamano):
        yield items[i:i + tamano]


def _firma(doc_sha: str, settings: Settings) -> str:
    return (f"{doc_sha}|{settings.embeddings.embedding_id}|"
            f"{settings.chunk_size}/{settings.chunk_overlap}")


def _documento_de(id_vector: str) -> str:
    return id_vector.split("#", 1)[0]


@dataclass
class ResultadoIngesta:
    subidos: list[str]       # documentos (re)subidos
    sin_cambios: list[str]   # documentos que ya estaban al día
    eliminados: list[str]    # documentos que ya no están en data/
    vectores_subidos: int
    vectores_en_namespace: int


def verificar_dimension(embeddings: Embeddings, dimension_indice: int) -> None:
    """Evita el error de subir vectores de 1536 dimensiones a un índice de 1024."""
    real = len(embeddings.embed_query("verificación de dimensión"))
    if real != dimension_indice:
        raise DimensionMismatchError(
            f"El modelo de embeddings genera vectores de {real} dimensiones y el índice "
            f"espera {dimension_indice}. Revisá EMBEDDINGS_MODEL / EMBEDDINGS_DIMENSION."
        )


def sincronizar(index: Any, embeddings: Embeddings, settings: Settings,
                *, rebuild: bool = False) -> ResultadoIngesta:
    """Sube a Pinecone sólo los documentos nuevos o modificados, y borra los eliminados."""
    ns = settings.namespace
    verificar_dimension(embeddings, settings.embeddings.dimension)
    chunks = dividir(cargar_documentos(settings.data_dir), settings.chunk_size,
                     settings.chunk_overlap)

    por_documento: dict[str, list[Document]] = {}
    for c in chunks:
        por_documento.setdefault(c.metadata["documento_id"], []).append(c)

    existentes = set() if rebuild else _ids_existentes(index, ns)
    if rebuild and _ids_existentes(index, ns):
        index.delete(delete_all=True, namespace=ns)

    # Firma guardada en el primer fragmento de cada documento ya indexado.
    primeros = [f"{d}#0" for d in por_documento if f"{d}#0" in existentes]
    firmas: dict[str, str] = {}
    for lote in _lotes(primeros, 100):
        for vid, vec in index.fetch(ids=lote, namespace=ns).vectors.items():
            firmas[_documento_de(vid)] = str((vec.metadata or {}).get("firma", ""))

    resultado = ResultadoIngesta([], [], [], 0, 0)
    for doc_id, partes in por_documento.items():
        firma = _firma(partes[0].metadata["doc_sha"], settings)
        previos = {i for i in existentes if _documento_de(i) == doc_id}
        if firmas.get(doc_id) == firma and len(previos) == len(partes):
            resultado.sin_cambios.append(doc_id)
            continue
        if previos:  # el documento cambió: se borran sus fragmentos viejos
            index.delete(ids=sorted(previos), namespace=ns)
        textos = [p.page_content for p in partes]
        vectores = embeddings.embed_documents(textos)
        registros = []
        for parte, valores in zip(partes, vectores, strict=True):
            meta = {k: v for k, v in parte.metadata.items() if k != "doc_sha" and v is not None}
            meta.update({"text": parte.page_content, "firma": firma,
                         "embedding_id": settings.embeddings.embedding_id})
            registros.append({"id": parte.metadata["chunk_id"], "values": valores,
                              "metadata": meta})
        for lote in _lotes(registros, LOTE_UPSERT):
            index.upsert(vectors=lote, namespace=ns)
        resultado.subidos.append(doc_id)
        resultado.vectores_subidos += len(registros)

    huerfanos = sorted(i for i in existentes if _documento_de(i) not in por_documento)
    if huerfanos:
        index.delete(ids=huerfanos, namespace=ns)
        resultado.eliminados = sorted({_documento_de(i) for i in huerfanos})

    resultado.vectores_en_namespace = len(chunks)
    return resultado


# --------------------------------------------------------------------------- CLI

def _imprimir_chunks(chunks: Iterable[Document]) -> None:
    total = 0
    for c in chunks:
        m = c.metadata
        pagina = f" · pág. {m['pagina']}" if "pagina" in m else ""
        print(f"{m['chunk_id']:<36} {m['tokens']:>4} tokens · {m['categoria']:<12} "
              f"{m['formato']}{pagina} · {m['seccion']}")
        total += 1
    print(f"\n{total} fragmentos")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingesta de documentos en Pinecone")
    parser.add_argument("--rebuild", action="store_true", help="Vaciar el namespace y subir todo")
    parser.add_argument("--ver-chunks", action="store_true", help="Mostrar fragmentos sin subir")
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
        if args.ver_chunks:
            _imprimir_chunks(dividir(cargar_documentos(settings.data_dir), settings.chunk_size,
                                     settings.chunk_overlap))
            return 0

        from setup_index import asegurar_indice, conectar

        pc = conectar(settings)
        asegurar_indice(pc, settings)
        r = sincronizar(pc.Index(settings.index_name), build_embeddings(settings), settings,
                        rebuild=args.rebuild)
    except (ValidationError, MissingAPIKeyError, FileNotFoundError, RAGError) as exc:
        print(f"No se pudo ingerir: {exc}")
        return 2
    except ERRORES_DE_SERVICIO as exc:
        print(f"Falló un servicio externo: {type(exc).__name__}: {exc}")
        return 2

    print(f"Índice '{settings.index_name}' · namespace '{settings.namespace}' · "
          f"embeddings {settings.embeddings.embedding_id}")
    print(f"  Subidos ({len(r.subidos)}): {', '.join(r.subidos) or '-'}")
    print(f"  Sin cambios ({len(r.sin_cambios)}): {', '.join(r.sin_cambios) or '-'}")
    if r.eliminados:
        print(f"  Eliminados ({len(r.eliminados)}): {', '.join(r.eliminados)}")
    print(f"  Vectores subidos: {r.vectores_subidos} · vectores en el namespace: "
          f"{r.vectores_en_namespace}")
    return 0


if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"),
                        format="%(levelname)-7s %(name)s: %(message)s")
    sys.exit(main())
