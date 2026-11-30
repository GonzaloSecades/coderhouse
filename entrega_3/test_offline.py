# Prueba OFFLINE: usa embeddings y LLM falsos, así que no necesita claves ni gasta créditos.
#
# Verifica:
#   1. Chunking: chunks de hasta 500 tokens y al menos 50 tokens compartidos entre
#      chunks consecutivos del mismo documento.
#   2. Persistencia: la segunda ingesta no vuelve a generar embeddings; se reindexa si
#      cambia un documento, el modelo, las reglas de corte o falta un chunk; y una
#      reindexación fallida conserva el índice anterior.
#   3. Embeddings no coincidentes: consultar con otro modelo lanza un error.
#   4. Cadena LCEL: solo acepta respuestas respaldadas por citas literales; rechaza
#      cifras o nombres inventados aunque citen un fragmento real; la abstención es
#      exactamente "No lo sé.".
#
#   python test_offline.py      -> "PASS: ..." y exit code 0, o "FAIL: ..." y exit code 1

import asyncio
import itertools
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import chromadb
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import ingesta
from ingesta import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLECCION,
    DATA_DIR,
    calcular_huella,
    cargar_documentos,
    configurar_logs,
    contar_tokens,
    fragmentar,
    ingestar,
    listar_archivos,
)
from rag import (
    EmbeddingsIncompatiblesError,
    EvidenciaInvalidaError,
    RetrieverChroma,
    construir_cadena,
)
from schemas import RESPUESTA_NO_SE


class EmbeddingsContador(DeterministicFakeEmbedding):
    """Embeddings falsos que cuentan cuántos textos se vectorizaron."""

    model: str = "fake-embeddings-a"
    textos_vectorizados: int = 0
    fallar: bool = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fallar:
            raise RuntimeError("API de embeddings caída")
        self.textos_vectorizados += len(texts)
        return super().embed_documents(texts)


class ModeloContador(FakeListChatModel):
    llamadas: int = 0

    def _call(self, *args, **kwargs) -> str:  # type: ignore[override]
        self.llamadas += 1
        return super()._call(*args, **kwargs)


def respuesta_json(
    en_contexto: bool, respuesta: str, evidencias: list[tuple[str, str]]
) -> str:
    return json.dumps(
        {
            "en_contexto": en_contexto,
            "respuesta": respuesta,
            "evidencias": [{"fragmento": f, "cita": c} for f, c in evidencias],
        },
        ensure_ascii=False,
    )


def check(condicion: bool, mensaje: str) -> None:
    if not condicion:
        raise AssertionError(mensaje)
    print(f"  ok - {mensaje}")


def overlap_tokens(anterior: str, siguiente: str) -> int:
    """Tokens del final de "anterior" que se repiten al inicio de "siguiente"."""
    for n in range(min(len(anterior), len(siguiente)), 0, -1):
        if anterior.endswith(siguiente[:n]):
            return contar_tokens(siguiente[:n])
    return 0


def probar_chunking() -> None:
    print("\n== 1. Chunking ==")
    docs = cargar_documentos(DATA_DIR)
    chunks = fragmentar(docs)
    tamanos = [contar_tokens(c.page_content) for c in chunks]
    check(len(chunks) > len(docs), f"{len(docs)} documentos -> {len(chunks)} chunks")
    check(max(tamanos) <= CHUNK_SIZE, f"chunk más grande: {max(tamanos)} tokens")
    pares = [
        (a, b)
        for a, b in itertools.pairwise(chunks)
        if a.metadata["fuente"] == b.metadata["fuente"]
    ]
    solapes = [overlap_tokens(a.page_content, b.page_content) for a, b in pares]
    check(
        min(solapes) >= CHUNK_OVERLAP,
        f"{len(pares)} pares consecutivos con overlap de {min(solapes)}-{max(solapes)} tokens",
    )
    check(len({c.id for c in chunks}) == len(chunks), "IDs de chunks únicos")
    check(all(c.metadata["seccion"] for c in chunks), "todos los chunks tienen sección")


def probar_persistencia(tmp: Path) -> None:
    print("\n== 2. Persistencia ==")
    data = tmp / "data"
    shutil.copytree(DATA_DIR, data)
    store = tmp / "vectorstore"

    emb = EmbeddingsContador(size=64)
    ingestar(data, store, emb)
    total = len(fragmentar(cargar_documentos(data)))
    check(emb.textos_vectorizados == total, f"primera ingesta vectoriza {total} chunks")

    antes = emb.textos_vectorizados
    ingestar(data, store, emb)
    check(emb.textos_vectorizados == antes, "segunda ingesta: 0 embeddings nuevos")

    coleccion = chromadb.PersistentClient(path=str(store)).get_collection(COLECCION)
    coleccion.delete(ids=[coleccion.get()["ids"][0]])
    ingestar(data, store, emb)
    check(emb.textos_vectorizados > antes, "falta un chunk -> se reindexa")

    archivos = listar_archivos(data)
    huella = calcular_huella(archivos, "m")
    original = ingesta.SEPARADORES
    ingesta.SEPARADORES = ["\n\n", " "]
    try:
        check(
            calcular_huella(archivos, "m") != huella,
            "cambiar SEPARADORES cambia la huella",
        )
    finally:
        ingesta.SEPARADORES = original

    archivo = archivos[0]
    archivo.write_text(archivo.read_text(encoding="utf-8") + "\nNota nueva.\n", "utf-8")
    antes = emb.textos_vectorizados
    ingestar(data, store, emb)
    check(emb.textos_vectorizados > antes, "documento modificado -> se reindexa")

    # Reindexación que falla a mitad de camino: el índice anterior debe quedar intacto.
    archivo.write_text(archivo.read_text(encoding="utf-8") + "\nOtra nota.\n", "utf-8")
    indice = ingestar(data, store, EmbeddingsContador(size=64, fallar=True))
    cliente = chromadb.PersistentClient(path=str(store))
    check(
        cliente.get_collection(COLECCION).count() == total
        and [c.name for c in cliente.list_collections()] == [COLECCION],
        f"reindexación fallida -> se conservan los {total} chunks anteriores",
    )
    check(
        len(indice.vectorstore.similarity_search("reembolso", k=3)) == 3,
        "el índice anterior sigue respondiendo consultas",
    )

    # Sin índice anterior utilizable, el error se propaga (no se devuelve algo vacío).
    try:
        ingestar(data, tmp / "vacio", EmbeddingsContador(size=64, fallar=True))
    except RuntimeError:
        check(True, "primera ingesta fallida -> lanza el error")
    else:
        raise AssertionError("la ingesta fallida sin índice previo no lanzó error")

    otro = EmbeddingsContador(size=64, model="fake-embeddings-b")
    ingestar(data, store, otro)
    check(otro.textos_vectorizados > 0, "otro modelo de embeddings -> se reindexa")


def probar_embeddings_incompatibles(tmp: Path) -> None:
    print("\n== 3. Embeddings no coincidentes ==")
    indice = ingestar(DATA_DIR, tmp / "vs_mismatch", EmbeddingsContador(size=64))
    try:
        RetrieverChroma(indice, EmbeddingsContador(size=64, model="otro-modelo"))
    except EmbeddingsIncompatiblesError as error:
        check(True, f"se detecta: {error}")
    else:
        raise AssertionError("no se detectó el modelo de embeddings distinto")


async def probar_cadena(tmp: Path) -> None:
    print("\n== 4. Cadena LCEL con LLM falso ==")
    emb = EmbeddingsContador(size=64)
    retriever = RetrieverChroma(ingestar(DATA_DIR, tmp / "vs_cadena", emb), emb)
    pregunta = "¿Cuánto me devuelven?"

    # Con embeddings falsos el orden es determinista: buscamos una línea real de F1
    # que tenga una cifra para armar una respuesta válida.
    f1 = (await retriever.abuscar(pregunta))[0].contenido
    linea = next(
        ln.strip(" -|*")
        for ln in f1.splitlines()
        if any(ch.isdigit() for ch in ln) and len(ln) > 20
    )
    cifra = next(tok.strip(".,%") for tok in linea.split() if tok[:1].isdigit())

    async def correr(*respuestas: str) -> tuple[ModeloContador, object]:
        modelo = ModeloContador(responses=list(respuestas))
        try:
            r = await construir_cadena(retriever, modelo).ainvoke(
                {"pregunta": pregunta}
            )
        except (EvidenciaInvalidaError, OutputParserException) as error:
            return modelo, error
        return modelo, r

    valida = respuesta_json(True, f"El dato es {cifra}.", [("F1", linea)])

    modelo, r = await correr(valida)
    check(
        modelo.llamadas == 1 and r.en_contexto and r.referencias[0].citas == [linea],
        "respuesta con cita literal -> aceptada con su cita",
    )

    # Afirmación inventada con un ID válido y una cita real (hallazgo de la revisión).
    modelo, r = await correr(
        *[respuesta_json(True, "La agencia ofrece viajes a Marte.", [("F1", linea)])]
        * 3
    )
    check(
        isinstance(r, EvidenciaInvalidaError) and modelo.llamadas == 3,
        "'viajes a Marte' citando F1 real -> rechazada",
    )

    # Cifra inventada: "1700" no se acepta aunque el contexto tenga un "70".
    modelo, r = await correr(
        respuesta_json(True, "Les devuelven USD 1700.", [("F1", linea)]), valida
    )
    check(modelo.llamadas == 2, "cifra sin respaldo -> reintento")

    # Cita que no está en el fragmento.
    modelo, r = await correr(
        respuesta_json(
            True, f"El dato es {cifra}.", [("F1", f"{cifra} dólares por día")]
        ),
        valida,
    )
    check(modelo.llamadas == 2, "cita inventada -> reintento")

    # Fragmento inexistente (top_k=4).
    modelo, r = await correr(
        respuesta_json(True, f"El dato es {cifra}.", [("F9", linea)]), valida
    )
    check(modelo.llamadas == 2, "fragmento F9 inexistente -> reintento")

    # Abstención con texto agregado: al usuario solo le llega "No lo sé.".
    modelo, r = await correr(
        respuesta_json(False, "No lo sé. El hotel incluido es Hotel Ejemplo.", [])
    )
    check(
        r.respuesta == RESPUESTA_NO_SE and r.referencias == [],
        "trampa con texto extra -> exactamente 'No lo sé.' sin referencias",
    )

    # Abstención que igual cita evidencia: contradictoria -> se rechaza, no se limpia.
    modelo, r = await correr(
        respuesta_json(False, "No lo sé.", [("F1", linea)]),
        respuesta_json(False, "No lo sé.", []),
    )
    check(modelo.llamadas == 2, "'No lo sé' con evidencias -> reintento")

    # Inventa un precio sin decir "No lo sé" ni citar nada -> 3 intentos y error.
    modelo, r = await correr(*[respuesta_json(False, "Cuesta USD 900.", [])] * 3)
    check(
        isinstance(r, OutputParserException) and modelo.llamadas == 3,
        "respuesta incoherente -> 3 intentos y error",
    )


def main() -> int:
    configurar_logs(logging.ERROR)
    tmp = Path(tempfile.mkdtemp(prefix="rag_offline_"))
    try:
        probar_chunking()
        probar_persistencia(tmp)
        probar_embeddings_incompatibles(tmp)
        asyncio.run(probar_cadena(tmp))
    except AssertionError as error:
        print(f"\nFAIL: {error}")
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nPASS: todas las pruebas offline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
