"""Tests offline: Pinecone en memoria + embeddings determinísticos. Sin red ni API keys."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pinecone.exceptions import PineconeApiException
from pydantic import ValidationError

from config import EmbeddingsSettings, Settings
from errores import (
    DimensionMismatchError,
    EmbeddingMismatchError,
    IndiceNoEncontradoError,
    IndiceVacioError,
    ServicioError,
)
from evaluate import Caso, calcular, cargar_golden_set, evaluar
from ingest import cargar_documentos, dividir, sincronizar
from retriever import Modo, RAGSystem, Resultado, tokenizar
from setup_index import asegurar_indice, verificar_indice
from tests.fakes import FakeIndex, FakePinecone, HashingEmbeddings

RAIZ = Path(__file__).parent.parent
DATA = RAIZ / "data"
DIM = 64


def make_settings(tmp_path: Path | None = None, **kw) -> Settings:
    data_dir = DATA
    if tmp_path is not None:
        data_dir = tmp_path / "data"
        if not data_dir.exists():
            shutil.copytree(DATA, data_dir)
    emb = EmbeddingsSettings(provider="pinecone", model=kw.pop("modelo", "fake-hashing"),
                             dimension=kw.pop("dimension", DIM))
    return Settings(pinecone_api_key="pk-test", data_dir=data_dir, embeddings=emb, **kw)


@pytest.fixture
def indexado(tmp_path):
    settings = make_settings(tmp_path)
    index = FakeIndex(DIM)
    sincronizar(index, HashingEmbeddings(DIM), settings)
    return settings, index


def sistema(settings, index, embeddings=None) -> RAGSystem:
    return RAGSystem(settings, index=index, embeddings=embeddings or HashingEmbeddings(DIM))


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- dataset

def test_dataset_tiene_los_tres_formatos_y_metadatos():
    unidades = cargar_documentos(DATA)
    formatos = {u.metadata["formato"] for u in unidades}
    assert formatos == {"md", "pdf", "json"}
    docs = {u.metadata["documento_id"] for u in unidades}
    assert len(docs) == 14
    pdf = [u for u in unidades if u.metadata["formato"] == "pdf"]
    assert [u.metadata["pagina"] for u in pdf] == list(range(1, len(pdf) + 1)) and len(pdf) > 1
    assert all("seccion" in u.metadata for u in unidades if u.metadata["formato"] == "json")
    assert all(u.metadata["etiquetas"] and u.metadata["categoria"] for u in unidades)


def test_chunks_respetan_tamano_y_metadata_valida_para_pinecone():
    chunks = dividir(cargar_documentos(DATA), 600, 80)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.metadata["tokens"] <= 600
        for valor in c.metadata.values():  # Pinecone no acepta null ni objetos anidados
            assert isinstance(valor, str | int | float | bool | list) and valor is not None


@pytest.mark.parametrize("cambio", [{"chunk_size": 400}, {"chunk_size": 900},
                                    {"chunk_size": 600, "chunk_overlap": 600},
                                    {"top_k": 5, "candidatos": 3}, {"peso_bm25": 1.5},
                                    {"index_name": "Mi_Indice!"}])
def test_settings_validan(cambio):
    with pytest.raises(ValidationError):
        make_settings(**cambio)


# ---------------------------------------------------------------- setup del índice

def test_crea_indice_serverless_si_no_existe():
    pc = FakePinecone()
    info = asegurar_indice(pc, make_settings(), intervalo=0)
    assert info.creado and info.dimension == DIM
    spec = pc.creados[0]["spec"]
    assert pc.creados[0]["metric"] == "cosine"
    assert (spec.cloud, spec.region) == ("aws", "us-east-1")


def test_reutiliza_indice_compatible():
    pc = FakePinecone()
    asegurar_indice(pc, make_settings(), intervalo=0)
    assert not asegurar_indice(pc, make_settings(), intervalo=0).creado
    assert len(pc.creados) == 1


def test_mismatch_de_dimensiones_en_el_setup():
    pc = FakePinecone()
    asegurar_indice(pc, make_settings(dimension=1536), intervalo=0)
    with pytest.raises(DimensionMismatchError, match="1536"):
        verificar_indice(pc, make_settings(dimension=1024))


def test_indice_inexistente():
    with pytest.raises(IndiceNoEncontradoError, match="setup_index.py"):
        verificar_indice(FakePinecone(), make_settings())


# ---------------------------------------------------------------- ingesta

def test_ingesta_guarda_texto_y_metadatos(indexado):
    settings, index = indexado
    vectores = index.datos[settings.namespace]
    _, meta = vectores["testing#0"]
    assert meta["text"] and meta["formato"] == "pdf" and meta["pagina"] == 1
    assert meta["categoria"] == "pruebas" and "TestClient" in meta["etiquetas"]
    assert meta["embedding_id"] == "pinecone:fake-hashing" and meta["firma"]


def test_segunda_ingesta_no_sube_nada(indexado):
    settings, index = indexado
    antes, emb = index.upserts, HashingEmbeddings(DIM)
    r = sincronizar(index, emb, settings)
    assert r.subidos == [] and len(r.sin_cambios) == 14
    assert index.upserts == antes and emb.llamadas == 0  # ni un embedding recalculado


def test_documento_modificado_reemplaza_sus_fragmentos(indexado):
    settings, index = indexado
    archivo = settings.data_dir / "operaciones" / "cors.md"
    archivo.write_text("# CORS\n\nVersión corta del documento.\n", encoding="utf-8")
    r = sincronizar(index, HashingEmbeddings(DIM), settings)
    assert r.subidos == ["cors"] and len(r.sin_cambios) == 13
    ids_cors = [i for i in index.datos[settings.namespace] if i.startswith("cors#")]
    assert ids_cors == ["cors#0"]  # los fragmentos viejos se borraron


def test_documento_eliminado_se_borra_del_indice(indexado):
    settings, index = indexado
    (settings.data_dir / "seguridad" / "security.md").unlink()
    r = sincronizar(index, HashingEmbeddings(DIM), settings)
    assert r.eliminados == ["security"]
    assert not any(i.startswith("security#") for i in index.datos[settings.namespace])


def test_rebuild_sube_todo(indexado):
    settings, index = indexado
    assert len(sincronizar(index, HashingEmbeddings(DIM), settings, rebuild=True).subidos) == 14


def test_namespace_aisla_los_datos(indexado):
    settings, index = indexado
    otro = settings.model_copy(update={"namespace": "otro-cliente"})
    sincronizar(index, HashingEmbeddings(DIM), otro)
    assert len(index.datos["otro-cliente"]) == len(index.datos[settings.namespace])


def test_dimension_del_modelo_distinta_a_la_del_indice(tmp_path):
    settings = make_settings(tmp_path)
    index = FakeIndex(DIM)
    with pytest.raises(DimensionMismatchError, match="32 dimensiones"):
        sincronizar(index, HashingEmbeddings(32), settings)
    assert index.upserts == 0  # se frena antes de subir nada


# ---------------------------------------------------------------- recuperador

def test_tokenizador_en_espanol():
    assert tokenizar("¿Cómo uso response_model_exclude_unset?") == [
        "uso", "response_model_exclude_unset", "response", "model", "exclude", "unset"]
    assert "httpexception" in tokenizar("Lanzá una HTTPException")


def test_buscar_devuelve_top_5_hibrido(indexado):
    s = sistema(*indexado)
    resultados = s.buscar("¿Para qué sirve response_model_exclude_unset?")
    assert len(resultados) == 5 and all(isinstance(r, Resultado) for r in resultados)
    assert "response-model" in {r.documento_id for r in resultados}
    assert [r.posicion for r in resultados] == [1, 2, 3, 4, 5]
    assert all(r.rank_bm25 or r.rank_vectorial for r in resultados)


def test_bm25_encuentra_el_identificador_exacto(indexado):
    bm25 = sistema(*indexado).buscar("response_model_exclude_unset", modo=Modo.BM25)
    assert {r.documento_id for r in bm25} == {"response-model"}


def test_fusion_rrf_premia_lo_que_aparece_en_ambos_rankings(indexado):
    busqueda = sistema(*indexado).buscar_todos("¿Cómo se usa TestClient para probar con pytest?")
    en_ambos = [r for r in busqueda.hibrido if r.rank_bm25 and r.rank_vectorial]
    if en_ambos:  # con RRF, un fragmento presente en los dos rankings encabeza la fusión
        assert busqueda.hibrido[0].origen == "ambos"


def test_corpus_bm25_sale_de_pinecone(indexado):
    settings, index = indexado
    s = sistema(settings, index)
    assert len(s.corpus) == len(index.datos[settings.namespace])
    assert all(d.page_content and "text" not in d.metadata for d in s.corpus)


def test_los_tres_modos_en_una_sola_busqueda(indexado):
    busqueda = sistema(*indexado).buscar_todos("TestClient pytest")
    for modo in Modo:
        assert len(busqueda.por_modo(modo)) == 5
    assert all(r.rank_bm25 == r.posicion for r in busqueda.bm25)
    assert all(r.rank_vectorial == r.posicion for r in busqueda.vectorial)


def test_filtro_por_categoria(indexado):
    busqueda = sistema(*indexado).buscar_todos("parámetros", categoria="pruebas")
    for modo in Modo:
        assert {r.categoria for r in busqueda.por_modo(modo)} == {"pruebas"}


def test_busqueda_asincrona(indexado):
    s = sistema(*indexado)

    async def varias():
        return await asyncio.gather(*(s.abuscar(q) for q in ["CORS", "TestClient", "Depends"]))

    assert [len(r) for r in run(varias())] == [5, 5, 5]


def test_namespace_vacio(tmp_path):
    with pytest.raises(IndiceVacioError, match="ingest.py"):
        sistema(make_settings(tmp_path), FakeIndex(DIM))


def test_embeddings_distintos_al_consultar(indexado):
    settings, index = indexado
    otro = settings.model_copy(update={"embeddings": EmbeddingsSettings(
        provider="ollama", model="bge-m3", dimension=DIM)})
    with pytest.raises(EmbeddingMismatchError, match="--rebuild"):
        sistema(otro, index)


# ---------------------------------------------------------------- excepciones acotadas (regla 1)

def test_error_de_pinecone_es_error_de_servicio(indexado):
    settings, index = indexado
    s = sistema(settings, index)
    index.falla_query = PineconeApiException(status=503, reason="Service Unavailable")
    with pytest.raises(ServicioError) as e:
        s.buscar("CORS")
    assert e.value.servicio == "búsqueda vectorial"


def test_un_bug_propio_no_se_oculta(indexado):
    """Un error de programación debe verse con su traceback, no como error controlado."""
    settings, index = indexado
    s = sistema(settings, index)
    index.falla_query = KeyError("bug: clave inexistente")
    with pytest.raises(KeyError):
        s.buscar("CORS")


# ---------------------------------------------------------------- evaluación

def test_golden_set_apunta_a_documentos_reales():
    casos = cargar_golden_set()
    docs = {u.metadata["documento_id"] for u in cargar_documentos(DATA)}
    assert len(casos) >= 5
    assert all(set(c.documento_id_esperado) <= docs for c in casos)
    assert {c.tipo for c in casos} == {"termino_exacto", "parafrasis"}


def _res(pos: int, doc: str) -> Resultado:
    return Resultado(posicion=pos, chunk_id=f"{doc}#{pos}", documento_id=doc, fuente="f",
                     categoria="c", extracto="x")


def test_metricas_precision_recall_mrr():
    top = [_res(1, "otro"), _res(2, "cors"), _res(3, "cors"), _res(4, "otro"), _res(5, "x")]
    m = calcular(top, ["cors"], 5, {"cors": 5})
    assert (m.precision, m.recall, m.rr, m.techo_precision) == (0.4, 1.0, 0.5, 1.0)
    falla = calcular(top, ["testing"], 5, {"testing": 3})
    assert (falla.precision, falla.recall, falla.rr, falla.techo_precision) == (0, 0, 0, 0.6)


def test_caso_acepta_varios_documentos_esperados():
    caso = Caso(pregunta="¿CORS?", documento_id_esperado=["cors", "middleware"])
    m = calcular([_res(1, "cors"), _res(2, "y")], caso.documento_id_esperado, 5, {})
    assert m.recall == 0.5


def test_evaluar_compara_los_tres_modos(indexado):
    reporte = evaluar(sistema(*indexado), cargar_golden_set())
    assert set(reporte["resumen"]) == {"hibrido", "bm25", "vectorial"}
    assert set(reporte["por_tipo"]) == {"termino_exacto", "parafrasis"}
    for r in reporte["resumen"].values():
        assert 0 <= r["precision@k"] <= r["techo_precision@k"] <= 1 and 0 <= r["recall@k"] <= 1
    json.dumps(reporte)  # serializable para --guardar


# ---------------------------------------------------------------- CLI sin credenciales

@pytest.mark.parametrize("script", ["setup_index.py", "ingest.py", "evaluate.py"])
def test_scripts_sin_api_key_fallan_con_mensaje_claro(script, tmp_path):
    import os

    env = {**os.environ, "PINECONE_API_KEY": "", "TOKENIZER": "aproximado"}
    r = subprocess.run([sys.executable, script], cwd=RAIZ, env=env, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 2 and "PINECONE_API_KEY" in r.stdout
    assert "Traceback" not in r.stderr
