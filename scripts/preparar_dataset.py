"""Arma la carpeta data/ a partir de la documentación oficial de FastAPI en español.

Uso (sólo hace falta para regenerar el dataset; data/ ya está en el repo):

    git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git fastapi
    git -C fastapi sparse-checkout set --no-cone "docs/es/**" "/LICENSE"
    python scripts/preparar_dataset.py fastapi

La documentación de FastAPI tiene licencia MIT (copyright Sebastián Ramírez);
se conserva el aviso en data/LICENSE-FastAPI.txt.

Qué hace:
- Limpia la sintaxis propia de MkDocs (anclas `{ #id }`, includes de código
  `{* ... *}`, bloques `/// tip`) y las etiquetas HTML, sin tocar los bloques de código.
- Organiza los documentos en carpetas por categoría (data/<categoria>/).
- Genera los tres formatos que acepta la ingesta: Markdown, un PDF (con
  páginas reales) y un JSON (con secciones).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from xml.sax.saxutils import escape

# documento_id: (archivo de origen, categoría, formato, título, etiquetas)
DOCUMENTOS: dict[str, tuple[str, str, str, list[str]]] = {
    "path-params": ("tutorial/path-params.md", "parametros", "md", ["path", "tipos", "enum"]),
    "query-params": ("tutorial/query-params.md", "parametros", "md", ["query", "opcionales"]),
    "query-params-str-validations": ("tutorial/query-params-str-validations.md", "parametros", "md",
                                     ["query", "validacion", "annotated"]),
    "body": ("tutorial/body.md", "cuerpo", "md", ["request-body", "pydantic"]),
    "body-nested-models": ("tutorial/body-nested-models.md", "cuerpo", "md", ["pydantic", "modelos"]),
    "response-model": ("tutorial/response-model.md", "respuestas", "md", ["response_model", "filtrado"]),
    "response-status-code": ("tutorial/response-status-code.md", "respuestas", "md", ["http", "status"]),
    "handling-errors": ("tutorial/handling-errors.md", "errores", "json", ["HTTPException", "excepciones"]),
    "dependencies": ("tutorial/dependencies/index.md", "dependencias", "md", ["Depends", "inyeccion"]),
    "security": ("tutorial/security/index.md", "seguridad", "md", ["OAuth2", "OpenID", "autenticacion"]),
    "background-tasks": ("tutorial/background-tasks.md", "operaciones", "md", ["BackgroundTasks", "asincronia"]),
    "middleware": ("tutorial/middleware.md", "operaciones", "md", ["middleware", "request"]),
    "cors": ("tutorial/cors.md", "operaciones", "md", ["CORS", "CORSMiddleware", "origenes"]),
    "testing": ("tutorial/testing.md", "pruebas", "pdf", ["TestClient", "pytest"]),
}

_ANCLA = re.compile(r"\s*\{\s*#[\w-]+\s*\}\s*$")
_INCLUDE = re.compile(r"^\{\*\s*(\S+).*?\*\}\s*$")
_ADMONICION = re.compile(r"^///\s*(\w+)(?:\s*\|\s*(.+))?\s*$")
_ETIQUETA = re.compile(r"</?[a-zA-Z][^<>]*>")


def limpiar_markdown(texto: str) -> str:
    salida: list[str] = []
    en_codigo = False
    for linea in texto.splitlines():
        if linea.lstrip().startswith("```"):
            en_codigo = not en_codigo
            salida.append(linea)
            continue
        if en_codigo:
            salida.append(linea)
            continue
        if m := _INCLUDE.match(linea.strip()):
            ruta = m.group(1).replace("../../", "")
            salida.append(f"*(Ejemplo de código en el repositorio de FastAPI: `{ruta}`)*")
            continue
        if linea.strip() == "///":
            continue
        if m := _ADMONICION.match(linea.strip()):
            salida.append(f"> **{(m.group(2) or m.group(1)).strip()}:**")
            continue
        linea = _ANCLA.sub("", linea) if linea.startswith("#") else linea
        salida.append(_ETIQUETA.sub("", linea))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(salida)).strip() + "\n"


def secciones(texto: str) -> tuple[str, list[dict[str, str]]]:
    """Divide un Markdown en (título, [{titulo, contenido}]) por encabezados ##."""
    titulo = texto.splitlines()[0].lstrip("# ").strip()
    partes = re.split(r"^## ", texto, flags=re.MULTILINE)
    resultado = [{"titulo": "Introducción", "contenido": partes[0].split("\n", 1)[1].strip()}]
    for parte in partes[1:]:
        encabezado, _, cuerpo = parte.partition("\n")
        resultado.append({"titulo": encabezado.strip(), "contenido": cuerpo.strip()})
    return titulo, [s for s in resultado if s["contenido"]]


def escribir_pdf(destino: Path, texto: str) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer

    estilos = getSampleStyleSheet()
    elementos = []
    bloque: list[str] = []
    en_codigo = False
    for linea in texto.splitlines():
        if linea.startswith("```"):
            if en_codigo:
                elementos.append(Preformatted("\n".join(bloque), estilos["Code"]))
                bloque = []
            en_codigo = not en_codigo
            continue
        if en_codigo:
            bloque.append(linea)
        elif linea.startswith("# "):
            elementos.append(Paragraph(escape(linea[2:]), estilos["Title"]))
        elif linea.startswith("## "):
            elementos.append(Paragraph(escape(linea[3:]), estilos["Heading2"]))
        elif linea.startswith("### "):
            elementos.append(Paragraph(escape(linea[4:]), estilos["Heading3"]))
        elif linea.strip():
            contenido = escape(linea.lstrip("*> ").replace("`", ""))
            elementos.append(Paragraph(contenido.replace("**", ""), estilos["BodyText"]))
        else:
            elementos.append(Spacer(1, 4))
    SimpleDocTemplate(str(destino), pagesize=A4, title=texto.splitlines()[0].lstrip("# "),
                      author="FastAPI (documentación oficial, MIT)").build(elementos)


def main(repo: Path) -> None:
    origen = repo / "docs" / "es" / "docs"
    data = Path(__file__).resolve().parent.parent / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir()
    catalogo: dict[str, dict] = {}

    for doc_id, (ruta, categoria, formato, etiquetas) in DOCUMENTOS.items():
        texto = limpiar_markdown((origen / ruta).read_text(encoding="utf-8"))
        carpeta = data / categoria
        carpeta.mkdir(exist_ok=True)
        titulo = texto.splitlines()[0].lstrip("# ").strip()
        if formato == "md":
            (carpeta / f"{doc_id}.md").write_text(texto, encoding="utf-8")
        elif formato == "json":
            titulo, partes = secciones(texto)
            registro = {"titulo": titulo, "secciones": partes}
            (carpeta / f"{doc_id}.json").write_text(
                json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            escribir_pdf(carpeta / f"{doc_id}.pdf", texto)
        catalogo[doc_id] = {"titulo": titulo, "etiquetas": etiquetas,
                            "origen": f"https://fastapi.tiangolo.com/es/{ruta.removesuffix('.md').removesuffix('/index')}/"}
        print(f"{categoria:<13} {doc_id}.{formato}")

    (data / "catalogo.json").write_text(json.dumps(catalogo, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    shutil.copy(repo / "LICENSE", data / "LICENSE-FastAPI.txt")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Uso: python scripts/preparar_dataset.py <carpeta del repo de FastAPI>")
    main(Path(sys.argv[1]))
