"""Excepciones del sistema y qué errores externos se consideran "de servicio".

Regla (devolución de la Entrega 1): sólo se capturan y traducen los errores
ESPERABLES de los servicios externos (Pinecone, Ollama, OpenAI, red). Un error
de programación (TypeError, KeyError, AttributeError...) NO se captura: tiene
que verse con su traceback completo para poder corregirlo.
"""

from __future__ import annotations


class RAGError(Exception):
    """Base de los errores propios del sistema."""


class ServicioError(RAGError):
    """Falló un servicio externo (Pinecone, proveedor de embeddings o la red)."""

    def __init__(self, servicio: str, causa: BaseException):
        super().__init__(f"Error de {servicio}: {type(causa).__name__}: {causa}")
        self.servicio = servicio
        self.causa = causa


class IndiceNoEncontradoError(RAGError):
    """El índice de Pinecone no existe todavía."""


class DimensionMismatchError(RAGError):
    """La dimensión del índice no coincide con la del modelo de embeddings."""


class EmbeddingMismatchError(RAGError):
    """Los vectores del índice se crearon con otro modelo de embeddings."""


class IndiceVacioError(RAGError):
    """El namespace no tiene documentos: falta correr la ingesta."""


def errores_de_servicio() -> tuple[type[BaseException], ...]:
    """Tipos de excepción que significan "falló un servicio externo".

    Se arma dinámicamente porque los SDKs de Ollama y OpenAI son opcionales.
    """
    tipos: list[type[BaseException]] = [ConnectionError, TimeoutError]

    from pinecone.exceptions import PineconeException

    tipos.append(PineconeException)
    try:
        from urllib3.exceptions import (
            HTTPError as Urllib3HTTPError,  # transporte del SDK de Pinecone
        )

        tipos.append(Urllib3HTTPError)
    except ImportError:  # pragma: no cover
        pass
    try:
        import httpx

        tipos.append(httpx.HTTPError)
    except ImportError:  # pragma: no cover
        pass
    try:
        from ollama import ResponseError

        tipos.append(ResponseError)
    except ImportError:  # pragma: no cover
        pass
    try:
        from openai import APIError

        tipos.append(APIError)
    except ImportError:  # pragma: no cover
        pass
    return tuple(tipos)


ERRORES_DE_SERVICIO = errores_de_servicio()
