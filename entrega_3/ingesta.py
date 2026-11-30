# Módulo de ingesta (setup): lee /data, fragmenta y persiste en ChromaDB.
#
# Flujo:  archivos .md/.txt -> Document -> chunks de hasta 500 tokens con 50 tokens de
#         overlap -> OpenAIEmbeddings -> colección persistente en ./vectorstore
#
# Antes de indexar calcula una "huella" (hash de los archivos + reglas de chunking +
# modelo de embeddings). Si la colección ya existe, está completa y tiene la misma huella,
# no vuelve a indexar: no se gasta tiempo ni se pagan embeddings de nuevo.
#
# La reindexación se arma en una colección temporal y solo reemplaza a la anterior cuando
# está completa. Si falla (por ejemplo, se cae la API de embeddings), el índice anterior
# sigue intacto.
#
#   python ingesta.py            # indexa solo si hace falta
#   python ingesta.py --forzar   # reconstruye la colección aunque esté al día

import argparse
import hashlib
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import tiktoken
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("ingesta")

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
COLECCION = "cumbre_sur_viajes"
EXTENSIONES = {".md", ".txt"}

# Un único modelo de embeddings para indexar Y para consultar (error #1 a evitar).
MODELO_EMBEDDINGS = "text-embedding-3-small"

# Chunking medido en tokens (no en caracteres), con el mismo tokenizer que usa OpenAI.
ENCODING = "cl100k_base"
CHUNK_SIZE = 500  # tamaño máximo de cada chunk, overlap incluido
CHUNK_OVERLAP = (
    50  # tokens del final de un chunk que se repiten al inicio del siguiente
)
# El splitter corta bloques más chicos para que, al sumar el overlap, el chunk no pase
# de CHUNK_SIZE. El margen absorbe que el overlap se ajusta a palabras completas.
MARGEN = 10
TAMANO_BLOQUE = CHUNK_SIZE - CHUNK_OVERLAP - MARGEN
# Orden de preferencia para cortar: primero por secciones del Markdown, después por
# párrafos, líneas, oraciones y, como último recurso, por palabras.
SEPARADORES = ["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]
# Se incrementa si cambian los metadatos que se guardan por chunk: fuerza a reindexar.
VERSION_ESQUEMA = 2

_encoding = tiktoken.get_encoding(ENCODING)


def contar_tokens(texto: str) -> int:
    return len(_encoding.encode(texto))


# --- Embeddings ---------------------------------------------------------------------------


def crear_embeddings(modelo: str = MODELO_EMBEDDINGS) -> Embeddings:
    """El mismo constructor lo usan la ingesta y el retriever."""
    from langchain_openai import OpenAIEmbeddings

    from config import settings  # import tardío: la prueba offline no necesita claves

    return OpenAIEmbeddings(model=modelo, api_key=settings.openai_api_key)


def nombre_modelo(embeddings: Embeddings) -> str:
    """Nombre que se guarda en la colección para detectar embeddings no coincidentes."""
    return str(getattr(embeddings, "model", None) or type(embeddings).__name__)


# --- Carga y chunking ---------------------------------------------------------------------


def listar_archivos(carpeta: Path = DATA_DIR) -> list[Path]:
    archivos = sorted(
        p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES
    )
    if not archivos:
        raise FileNotFoundError(f"no hay archivos .md o .txt en {carpeta}")
    return archivos


def cargar_documentos(carpeta: Path = DATA_DIR) -> list[Document]:
    documentos = []
    for ruta in listar_archivos(carpeta):
        texto = ruta.read_text(encoding="utf-8")
        titulo = next(
            (
                linea[2:].strip()
                for linea in texto.splitlines()
                if linea.startswith("# ")
            ),
            ruta.stem,
        )
        documentos.append(
            Document(
                page_content=texto, metadata={"fuente": ruta.name, "titulo": titulo}
            )
        )
    logger.info("Documentos cargados: %d", len(documentos))
    return documentos


def crear_splitter() -> RecursiveCharacterTextSplitter:
    # from_tiktoken_encoder hace que chunk_size se cuente en tokens. El overlap del
    # splitter queda en 0: cuando corta en un encabezado no puede arrastrar texto del
    # bloque anterior, así que el overlap se agrega después en agregar_overlap().
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING,
        chunk_size=TAMANO_BLOQUE,
        chunk_overlap=0,
        separators=SEPARADORES,
        add_start_index=True,  # posición del chunk en el texto original
    )


def cola_de_tokens(texto: str, tokens: int = CHUNK_OVERLAP) -> str:
    """El final más corto de "texto", cortado en palabra completa, con >= tokens."""
    inicios = [0] + [m.end() for m in re.finditer(r"\s+", texto)]
    for inicio in reversed(inicios):
        cola = texto[inicio:]
        if contar_tokens(cola) >= tokens:
            return cola
    return texto


_ENCABEZADO = re.compile(r"^#{2,3} (.+)$", re.MULTILINE)


def _seccion(texto: str, inicio: int, por_defecto: str) -> str:
    """Último encabezado ## o ### que aparece antes (o al comienzo) del bloque."""
    seccion = por_defecto
    for match in _ENCABEZADO.finditer(texto):
        if match.start() > inicio:
            break
        seccion = match.group(1).strip()
    return seccion


def fragmentar(documentos: list[Document]) -> list[Document]:
    splitter = crear_splitter()
    chunks: list[Document] = []
    for doc in documentos:
        bloques = splitter.split_documents([doc])
        for i, bloque in enumerate(bloques):
            fuente = bloque.metadata["fuente"]
            # Overlap: los últimos ~50 tokens del bloque anterior del mismo documento.
            prefijo = cola_de_tokens(bloques[i - 1].page_content) + "\n" if i else ""
            chunks.append(
                Document(
                    id=f"{fuente}#{i:02d}",
                    page_content=prefijo + bloque.page_content,
                    metadata={
                        **bloque.metadata,
                        "chunk": i,
                        "seccion": _seccion(
                            doc.page_content,
                            bloque.metadata["start_index"],
                            doc.metadata["titulo"],
                        ),
                    },
                )
            )
    logger.info(
        "Chunking: %d chunks (hasta %d tokens, overlap=%d)",
        len(chunks),
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )
    return chunks


# --- Persistencia en ChromaDB -------------------------------------------------------------


@dataclass
class Indice:
    """Vectorstore listo para consultar + los metadatos de su colección."""

    vectorstore: Chroma
    metadatos: dict[str, Any]


def calcular_huella(archivos: list[Path], modelo_embeddings: str) -> str:
    """Hash de todo lo que, si cambia, obliga a reindexar."""
    h = hashlib.sha256()
    reglas = [
        VERSION_ESQUEMA,
        modelo_embeddings,
        ENCODING,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
        TAMANO_BLOQUE,
        SEPARADORES,
    ]
    h.update(repr(reglas).encode())
    for ruta in archivos:
        h.update(ruta.name.encode())
        h.update(ruta.read_bytes())
    return h.hexdigest()


def obtener_coleccion(cliente: ClientAPI, nombre: str = COLECCION) -> Collection | None:
    try:
        return cliente.get_collection(nombre)
    except NotFoundError:
        return None


def esta_completa(coleccion: Collection) -> bool:
    """La ingesta terminó y no falta ningún chunk."""
    meta = coleccion.metadata or {}
    return bool(meta.get("huella")) and coleccion.count() == meta.get("chunks")


def abrir_indice(
    cliente: ClientAPI, embeddings: Embeddings, nombre: str = COLECCION
) -> Indice:
    vectorstore = Chroma(
        client=cliente,
        collection_name=nombre,
        embedding_function=embeddings,
        create_collection_if_not_exists=False,
    )
    return Indice(vectorstore, dict(cliente.get_collection(nombre).metadata or {}))


def _construir_coleccion(
    cliente: ClientAPI,
    nombre: str,
    embeddings: Embeddings,
    chunks: list[Document],
    metadatos: dict[str, Any],
) -> None:
    vectorstore = Chroma(
        client=cliente,
        collection_name=nombre,
        embedding_function=embeddings,
        collection_metadata=metadatos,
        # Distancia coseno: similitud = 1 - distancia.
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    vectorstore.add_documents(chunks, ids=[c.id for c in chunks])
    guardados = cliente.get_collection(nombre).count()
    if guardados != len(chunks):
        raise RuntimeError(f"se guardaron {guardados} de {len(chunks)} chunks")


def ingestar(
    data_dir: Path = DATA_DIR,
    persist_dir: Path = VECTORSTORE_DIR,
    embeddings: Embeddings | None = None,
    forzar: bool = False,
    nombre: str = COLECCION,
) -> Indice:
    """Deja la colección lista y la devuelve. Solo indexa si hace falta (o si forzar)."""
    embeddings = embeddings or crear_embeddings()
    modelo = nombre_modelo(embeddings)
    archivos = listar_archivos(data_dir)
    huella = calcular_huella(archivos, modelo)

    cliente = chromadb.PersistentClient(path=str(persist_dir))
    existente = obtener_coleccion(cliente, nombre)
    meta = (existente.metadata or {}) if existente is not None else {}

    # 1) ¿Ya existe, está completa y al día? Entonces no se reindexa.
    if existente is not None and not forzar:
        if meta.get("huella") == huella and esta_completa(existente):
            logger.info(
                "La colección '%s' ya está indexada (%d chunks, embeddings=%s). "
                "Se omite la ingesta.",
                nombre,
                existente.count(),
                meta.get("modelo_embeddings"),
            )
            return abrir_indice(cliente, embeddings, nombre)
        if not esta_completa(existente):
            motivo = "la colección está incompleta"
        elif meta.get("modelo_embeddings") != modelo:
            motivo = "cambió el modelo de embeddings"
        else:
            motivo = "cambiaron los documentos o las reglas de chunking"
        logger.info("Hay que reindexar: %s.", motivo)

    # 2) Se arma la versión nueva en una colección temporal.
    temporal = f"{nombre}-nuevo"
    if obtener_coleccion(cliente, temporal) is not None:
        cliente.delete_collection(temporal)  # resto de un intento anterior

    chunks = fragmentar(cargar_documentos(data_dir))
    metadatos = {
        "huella": huella,
        "modelo_embeddings": modelo,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "documentos": len(archivos),
        "chunks": len(chunks),
    }
    logger.info("Generando embeddings con '%s' en %s ...", modelo, persist_dir)
    try:
        _construir_coleccion(cliente, temporal, embeddings, chunks, metadatos)
    except Exception as error:
        if obtener_coleccion(cliente, temporal) is not None:
            cliente.delete_collection(temporal)
        # Si el índice anterior sirve (completo y con el mismo modelo), se sigue usando.
        if (
            existente is not None
            and esta_completa(existente)
            and meta.get("modelo_embeddings") == modelo
        ):
            logger.warning(
                "Falló la reindexación (%s). Se mantiene el índice anterior.", error
            )
            return abrir_indice(cliente, embeddings, nombre)
        raise

    # 3) La versión nueva está completa: recién ahora reemplaza a la anterior.
    if existente is not None:
        cliente.delete_collection(nombre)
    cliente.get_collection(temporal).modify(name=nombre)
    logger.info("Ingesta completa: %d chunks en '%s'", len(chunks), nombre)
    return abrir_indice(cliente, embeddings, nombre)


def configurar_logs(nivel: int = logging.INFO) -> None:
    """Formato de logs legible; silencia el ruido de las librerías HTTP."""
    logging.basicConfig(
        level=nivel,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    for ruidoso in ("httpx", "httpx2", "httpcore", "openai", "anthropic", "chromadb"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexa /data en ChromaDB.")
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="reconstruye la colección aunque esté al día",
    )
    args = parser.parse_args()

    configurar_logs()
    indice = ingestar(forzar=args.forzar)
    datos = indice.vectorstore.get(include=["metadatas", "documents"])
    filas = sorted(zip(datos["ids"], datos["metadatas"], datos["documents"]))
    for id_, meta, texto in filas:
        print(
            f"  {id_:<40} {contar_tokens(texto):>3} tokens  sección: {meta['seccion']}"
        )
