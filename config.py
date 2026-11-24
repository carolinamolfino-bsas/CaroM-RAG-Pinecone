"""Configuración del sistema (validada con Pydantic y leída del .env).

El repo es autocontenido: no depende de las entregas anteriores.
"""

from __future__ import annotations

import os
import re
from enum import StrEnum
from pathlib import Path

from langchain_core.embeddings import Embeddings
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)


class MissingAPIKeyError(ValueError):
    """Falta una API key obligatoria en el .env."""


class EmbeddingsProvider(StrEnum):
    PINECONE = "pinecone"   # embeddings alojados en Pinecone (sólo pide PINECONE_API_KEY)
    OLLAMA = "ollama"       # locales y gratis
    OPENAI = "openai"       # requiere OPENAI_API_KEY


# Modelo por defecto y su dimensión. La dimensión del índice DEBE coincidir.
MODELOS_POR_DEFECTO: dict[EmbeddingsProvider, tuple[str, int]] = {
    # llama-text-embed-v2: multilingüe (incluye español) y admite 2048 tokens por entrada,
    # así un fragmento de 600-800 tokens no se trunca (multilingual-e5-large corta en 507).
    EmbeddingsProvider.PINECONE: ("llama-text-embed-v2", 1024),
    EmbeddingsProvider.OLLAMA: ("bge-m3", 1024),
    EmbeddingsProvider.OPENAI: ("text-embedding-3-small", 1536),
}

DIMENSIONES_CONOCIDAS: dict[str, int] = {
    "multilingual-e5-large": 1024,
    "llama-text-embed-v2": 1024,
    "bge-m3": 1024,
    "nomic-embed-text": 768,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


class EmbeddingsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: EmbeddingsProvider = EmbeddingsProvider.PINECONE
    model: str = Field(min_length=1)
    dimension: int = Field(gt=0, le=20_000)
    base_url: str | None = None

    @property
    def embedding_id(self) -> str:
        """Se guarda en cada vector para detectar mezclas de modelos."""
        return f"{self.provider.value}:{self.model}"

    @classmethod
    def from_env(cls) -> EmbeddingsSettings:
        provider = EmbeddingsProvider((os.getenv("EMBEDDINGS_PROVIDER") or "pinecone").lower())
        modelo_default, dim_default = MODELOS_POR_DEFECTO[provider]
        modelo = os.getenv("EMBEDDINGS_MODEL") or modelo_default
        dimension = os.getenv("EMBEDDINGS_DIMENSION") or DIMENSIONES_CONOCIDAS.get(modelo)
        if dimension is None:
            raise ValueError(
                f"No conozco la dimensión del modelo '{modelo}'. "
                "Indicala con EMBEDDINGS_DIMENSION en el .env."
            )
        default_url = "http://localhost:11434" if provider is EmbeddingsProvider.OLLAMA else None
        return cls(provider=provider, model=modelo, dimension=int(dimension),
                   base_url=os.getenv("EMBEDDINGS_BASE_URL") or default_url)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pinecone_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # Pinecone: nombres en minúsculas, números y guiones.
    index_name: str = Field(default="carom-rag-fastapi", pattern=r"^[a-z0-9][a-z0-9-]{0,44}$")
    namespace: str = Field(default="fastapi-es", min_length=1, max_length=64)
    cloud: str = "aws"
    region: str = "us-east-1"  # la única región del plan gratuito (Starter)
    metric: str = Field(default="cosine", pattern=r"^(cosine|dotproduct|euclidean)$")
    data_dir: Path = Path("data")
    # Consigna: punto medio de ~500-800 tokens.
    chunk_size: int = Field(default=600, ge=500, le=800)
    chunk_overlap: int = Field(default=80, ge=0, le=200)
    top_k: int = Field(default=5, ge=1, le=20)
    candidatos: int = Field(default=10, ge=1, le=50,
                            description="Resultados que aporta cada recuperador antes de fusionar")
    peso_bm25: float = Field(default=0.5, ge=0, le=1,
                             description="Peso de BM25 en el EnsembleRetriever (vectorial = 1 - peso)")
    embeddings: EmbeddingsSettings

    @field_validator("index_name", mode="before")
    @classmethod
    def _normalizar_indice(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v

    @model_validator(mode="after")
    def _coherencia(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap debe ser menor que chunk_size")
        if self.candidatos < self.top_k:
            raise ValueError("candidatos debe ser mayor o igual que top_k")
        return self

    def require_pinecone_key(self) -> str:
        if self.pinecone_api_key is None:
            raise MissingAPIKeyError(
                "Falta PINECONE_API_KEY. Creá una cuenta gratuita en https://app.pinecone.io, "
                "copiá la API key y pegala en el archivo .env."
            )
        return self.pinecone_api_key.get_secret_value()

    @classmethod
    def from_env(cls) -> Settings:
        data: dict = {"embeddings": EmbeddingsSettings.from_env()}
        for env, field in (
            ("PINECONE_API_KEY", "pinecone_api_key"),
            ("OPENAI_API_KEY", "openai_api_key"),
            ("INDEX_NAME", "index_name"),
            ("PINECONE_NAMESPACE", "namespace"),
            ("PINECONE_CLOUD", "cloud"),
            ("PINECONE_REGION", "region"),
            ("DATA_DIR", "data_dir"),
            ("CHUNK_SIZE", "chunk_size"),
            ("CHUNK_OVERLAP", "chunk_overlap"),
            ("TOP_K", "top_k"),
            ("CANDIDATOS", "candidatos"),
            ("PESO_BM25", "peso_bm25"),
        ):
            if (value := os.getenv(env)) not in (None, ""):
                data[field] = value
        return cls(**data)


def build_embeddings(settings: Settings) -> Embeddings:
    """Crea el modelo de embeddings. Se usa el MISMO para indexar y para consultar."""
    emb = settings.embeddings
    if emb.provider is EmbeddingsProvider.PINECONE:
        from langchain_pinecone import PineconeEmbeddings

        return PineconeEmbeddings(model=emb.model,
                                  pinecone_api_key=SecretStr(settings.require_pinecone_key()))

    if emb.provider is EmbeddingsProvider.OLLAMA:
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=emb.model, base_url=emb.base_url)

    if settings.openai_api_key is None:
        raise MissingAPIKeyError("Falta OPENAI_API_KEY para EMBEDDINGS_PROVIDER=openai.")
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=emb.model, api_key=settings.openai_api_key,
                            base_url=emb.base_url)


_SLUG = re.compile(r"[^a-z0-9-]+")


def slug(texto: str) -> str:
    """Convierte un nombre de archivo en un id válido y estable."""
    return _SLUG.sub("-", texto.lower()).strip("-")
