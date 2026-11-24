"""Setup de Pinecone: verifica si el índice existe y lo crea si hace falta (Serverless).

    python setup_index.py

- Si el índice no existe, lo crea con la dimensión del modelo de embeddings
  configurado (ej. 1024 para multilingual-e5-large, 1536 para text-embedding-3-small).
- Si ya existe, verifica que su dimensión y su métrica coincidan con la
  configuración. Si no coinciden, frena con un error claro en vez de dejar que
  la ingesta falle más adelante (error común: "mismatch de dimensiones").
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from pydantic import ValidationError

from config import MissingAPIKeyError, Settings
from errores import ERRORES_DE_SERVICIO, DimensionMismatchError, IndiceNoEncontradoError

logger = logging.getLogger("rag")


@dataclass
class InfoIndice:
    nombre: str
    dimension: int
    metrica: str
    creado: bool  # True = se creó ahora; False = ya existía


def conectar(settings: Settings) -> Pinecone:
    return Pinecone(api_key=settings.require_pinecone_key())


def _campo(objeto: Any, nombre: str) -> Any:
    """Lee un campo de los modelos del SDK, que admiten atributo o clave."""
    valor = getattr(objeto, nombre, None)
    if valor is None and isinstance(objeto, dict):
        valor = objeto.get(nombre)
    return valor


def _listo(descripcion: Any) -> bool:
    estado = _campo(descripcion, "status")
    return bool(_campo(estado, "ready")) if estado is not None else False


def verificar_indice(pc: Pinecone, settings: Settings) -> InfoIndice:
    """Verifica que el índice exista y sea compatible con la configuración."""
    if not pc.has_index(settings.index_name):
        raise IndiceNoEncontradoError(
            f"No existe el índice '{settings.index_name}'. Corré primero: python setup_index.py"
        )
    desc = pc.describe_index(settings.index_name)
    dimension, metrica = int(_campo(desc, "dimension")), str(_campo(desc, "metric"))
    if dimension != settings.embeddings.dimension:
        raise DimensionMismatchError(
            f"El índice '{settings.index_name}' tiene dimensión {dimension}, pero el modelo "
            f"'{settings.embeddings.model}' genera vectores de {settings.embeddings.dimension}. "
            "Usá el modelo con el que se creó el índice, u otro INDEX_NAME para crear uno nuevo."
        )
    if metrica != settings.metric:
        raise DimensionMismatchError(
            f"El índice usa la métrica '{metrica}' y la configuración pide '{settings.metric}'."
        )
    return InfoIndice(settings.index_name, dimension, metrica, creado=False)


def asegurar_indice(pc: Pinecone, settings: Settings, *, espera_max: float = 180,
                    intervalo: float = 2) -> InfoIndice:
    """Crea el índice Serverless si no existe; si existe, lo valida."""
    if pc.has_index(settings.index_name):
        return verificar_indice(pc, settings)

    logger.info("Creando índice Serverless '%s' (%d dim, %s, %s/%s)...", settings.index_name,
                settings.embeddings.dimension, settings.metric, settings.cloud, settings.region)
    pc.create_index(
        name=settings.index_name,
        dimension=settings.embeddings.dimension,
        metric=settings.metric,
        spec=ServerlessSpec(cloud=settings.cloud, region=settings.region),
        deletion_protection="disabled",
        tags={"proyecto": "carom-rag", "embeddings": settings.embeddings.model},
    )
    limite = time.monotonic() + espera_max
    while not _listo(pc.describe_index(settings.index_name)):
        if time.monotonic() > limite:
            raise TimeoutError(f"El índice '{settings.index_name}' no quedó listo a tiempo.")
        time.sleep(intervalo)
    return InfoIndice(settings.index_name, settings.embeddings.dimension, settings.metric,
                      creado=True)


def main() -> int:
    try:
        settings = Settings.from_env()
        info = asegurar_indice(conectar(settings), settings)
    except (ValidationError, MissingAPIKeyError, DimensionMismatchError) as exc:
        print(f"Configuración inválida: {exc}")
        return 2
    except ERRORES_DE_SERVICIO as exc:
        print(f"No se pudo conectar con Pinecone: {type(exc).__name__}: {exc}")
        return 2
    accion = "Creado" if info.creado else "Ya existía y es compatible"
    print(f"{accion}: índice '{info.nombre}' · {info.dimension} dimensiones · métrica "
          f"{info.metrica} · Serverless {settings.cloud}/{settings.region} · "
          f"embeddings {settings.embeddings.embedding_id}")
    return 0


if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                        format="%(levelname)-7s %(name)s: %(message)s")
    sys.exit(main())
