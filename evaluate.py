"""Evaluación del recuperador con un "Golden Set": Precision@k, Recall@k y MRR.

    python evaluate.py                              # top-5, compara híbrido vs BM25 vs vectorial
    python evaluate.py --guardar ejemplos/evaluacion_pinecone.json

Golden set (evals/golden_set.json): pares {"pregunta", "documento_id_esperado", "tipo"}.
Un fragmento recuperado es "relevante" si pertenece al documento esperado.

- Recall@k:    ¿está el documento correcto entre los k recuperados? (1 o 0 por pregunta)
- Precision@k: ¿qué proporción de los k fragmentos recuperados es del documento correcto?
- MRR:         1 / posición del primer fragmento relevante (1.0 si está primero).

Ojo con Precision@5: si el documento correcto sólo tiene 2 fragmentos, el
máximo posible es 2/5 = 0,40. Por eso también se informa la precisión máxima
alcanzable y la precisión relativa a ese techo.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

from config import MissingAPIKeyError, Settings
from errores import ERRORES_DE_SERVICIO, RAGError
from retriever import Modo, RAGSystem, Resultado

GOLDEN_SET = Path(__file__).parent / "evals" / "golden_set.json"


class Caso(BaseModel):
    pregunta: str = Field(min_length=3)
    documento_id_esperado: list[str] = Field(min_length=1)
    tipo: str = "general"

    @field_validator("documento_id_esperado", mode="before")
    @classmethod
    def _a_lista(cls, v: object) -> object:
        return [v] if isinstance(v, str) else v


class Metricas(BaseModel):
    precision: float
    recall: float
    rr: float  # reciprocal rank
    techo_precision: float


def cargar_golden_set(path: Path = GOLDEN_SET) -> list[Caso]:
    return [Caso.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]


def calcular(resultados: list[Resultado], esperados: list[str], k: int,
             fragmentos_por_doc: dict[str, int]) -> Metricas:
    """Métricas de UNA pregunta sobre su top-k."""
    top = resultados[:k]
    relevantes = [r for r in top if r.documento_id in esperados]
    encontrados = {r.documento_id for r in relevantes}
    primero = next((r.posicion for r in top if r.documento_id in esperados), None)
    maximo_relevantes = min(k, sum(fragmentos_por_doc.get(d, 0) for d in esperados))
    return Metricas(
        precision=len(relevantes) / k,
        recall=len(encontrados) / len(esperados),
        rr=1 / primero if primero else 0.0,
        techo_precision=maximo_relevantes / k,
    )


def promedio(metricas: list[Metricas]) -> dict[str, float]:
    p = mean(m.precision for m in metricas)
    techo = mean(m.techo_precision for m in metricas)
    return {
        "precision@k": round(p, 3),
        "recall@k": round(mean(m.recall for m in metricas), 3),
        "mrr": round(mean(m.rr for m in metricas), 3),
        "techo_precision@k": round(techo, 3),
        "precision_relativa": round(p / techo, 3) if techo else 0.0,
    }


def evaluar(sistema: RAGSystem, casos: list[Caso]) -> dict:
    k = sistema.settings.top_k
    fragmentos_por_doc: dict[str, int] = {}
    for d in sistema.corpus:
        doc = str(d.metadata.get("documento_id"))
        fragmentos_por_doc[doc] = fragmentos_por_doc.get(doc, 0) + 1

    por_modo: dict[Modo, list[Metricas]] = {m: [] for m in Modo}
    detalle = []
    for caso in casos:
        busqueda = sistema.buscar_todos(caso.pregunta)
        fila: dict = {"pregunta": caso.pregunta, "tipo": caso.tipo,
                      "esperado": caso.documento_id_esperado}
        for modo in Modo:
            resultados = busqueda.por_modo(modo)
            m = calcular(resultados, caso.documento_id_esperado, k, fragmentos_por_doc)
            por_modo[modo].append(m)
            fila[modo.value] = {**m.model_dump(),
                                "recuperados": [r.chunk_id for r in resultados]}
        detalle.append(fila)

    tipos = sorted({c.tipo for c in casos})
    resumen = {modo.value: promedio(por_modo[modo]) for modo in Modo}
    por_tipo = {
        t: {modo.value: promedio([m for m, c in zip(por_modo[modo], casos, strict=True)
                                  if c.tipo == t]) for modo in Modo}
        for t in tipos
    }
    return {"k": k, "casos": len(casos), "resumen": resumen, "por_tipo": por_tipo,
            "detalle": detalle}


def imprimir(reporte: dict) -> None:
    k = reporte["k"]
    print(f"\nGolden set: {reporte['casos']} preguntas · top-{k}\n")
    print(f"{'pregunta':<62} {'esperado':<28} {'híbrido':>8} {'BM25':>6} {'vect.':>6}")
    print("-" * 114)
    for f in reporte["detalle"]:
        marcas = [("✔" if f[m]["recall"] else "✘") + f" {f[m]['precision']:.1f}"
                  for m in ("hibrido", "bm25", "vectorial")]
        print(f"{f['pregunta'][:61]:<62} {', '.join(f['esperado'])[:27]:<28} "
              f"{marcas[0]:>8} {marcas[1]:>6} {marcas[2]:>6}")
    print("-" * 114)
    print("✔/✘ = Recall@5 de la pregunta · número = Precision@5\n")

    print(f"{'Modo':<11} {'Recall@'+str(k):>9} {'Precision@'+str(k):>12} {'MRR':>6} "
          f"{'Techo P@'+str(k):>10} {'P relativa':>11}")
    for modo, r in reporte["resumen"].items():
        print(f"{modo:<11} {r['recall@k']:>9.2f} {r['precision@k']:>12.2f} {r['mrr']:>6.2f} "
              f"{r['techo_precision@k']:>10.2f} {r['precision_relativa']:>11.2f}")
    print("\nRecall@5 por tipo de pregunta:")
    for tipo, modos in reporte["por_tipo"].items():
        valores = " · ".join(f"{m} {v['recall@k']:.2f}" for m, v in modos.items())
        print(f"  {tipo:<16} {valores}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluación Precision@k / Recall@k")
    parser.add_argument("--golden", type=Path, default=GOLDEN_SET)
    parser.add_argument("--guardar", type=Path, help="Guardar el reporte completo en JSON")
    args = parser.parse_args()
    try:
        settings = Settings.from_env()
        reporte = evaluar(RAGSystem(settings), cargar_golden_set(args.golden))
    except (ValidationError, MissingAPIKeyError, RAGError, FileNotFoundError) as exc:
        print(f"No se pudo evaluar: {exc}")
        return 2
    except ERRORES_DE_SERVICIO as exc:
        print(f"Falló un servicio externo: {type(exc).__name__}: {exc}")
        return 2

    imprimir(reporte)
    if args.guardar:
        reporte = {"fecha": datetime.now().isoformat(timespec="seconds"),
                   "indice": settings.index_name, "namespace": settings.namespace,
                   "embeddings": settings.embeddings.embedding_id,
                   "chunking": f"{settings.chunk_size}/{settings.chunk_overlap}",
                   "peso_bm25": settings.peso_bm25, **reporte}
        args.guardar.parent.mkdir(parents=True, exist_ok=True)
        args.guardar.write_text(json.dumps(reporte, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        print(f"\nReporte guardado en {args.guardar}")
    return 0


if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"),
                        format="%(levelname)-7s %(name)s: %(message)s")
    sys.exit(main())
