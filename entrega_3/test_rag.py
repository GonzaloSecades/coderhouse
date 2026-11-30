# Prueba de la consigna contra la API REAL (consume créditos):
#
#   1. Una pregunta cuya respuesta SÍ está en los documentos. Pide dos datos que están en
#      archivos distintos (hotel -> catálogo; reembolso -> política de cancelaciones).
#   2. Una "pregunta trampa" cuya respuesta NO está: el sistema debe devolver exactamente
#      "No lo sé." sin referencias.
#
#   python test_rag.py                      -> "PASS: ..." y exit code 0, o "FAIL" y 1
#   LLM_PROVIDER=anthropic python test_rag.py

import asyncio
import sys

from ingesta import configurar_logs
from rag import get_rag_response, normalizar, numeros
from schemas import RESPUESTA_NO_SE, RespuestaRAG

CATALOGO = "catalogo_paquetes_montana.md"
POLITICA = "politica_cancelaciones_y_cambios.md"


def citas_de(r: RespuestaRAG, fuente: str) -> str:
    return " ".join(
        c for ref in r.referencias if ref.fuente == fuente for c in ref.citas
    )


def verificar_en_documentos(r: RespuestaRAG) -> list[str]:
    errores = []
    if not r.en_contexto:
        errores.append("en_contexto debería ser true")
    # Cifras como valores completos: "1700" no cuenta como "70".
    for cifra in ("70", "735"):
        if cifra not in numeros(r.respuesta):
            errores.append(f"la respuesta debería incluir el valor {cifra}")
    if "lago escondido" not in normalizar(r.respuesta):
        errores.append("la respuesta debería nombrar la Hostería Lago Escondido")
    # Cada dato tiene que estar respaldado por una cita de su propio documento.
    if "lago escondido" not in normalizar(citas_de(r, CATALOGO)):
        errores.append(f"falta una cita de {CATALOGO} con el hotel")
    if not {"70", "735"} & numeros(citas_de(r, POLITICA)):
        errores.append(f"falta una cita de {POLITICA} con el reembolso")
    return errores


def verificar_trampa(r: RespuestaRAG) -> list[str]:
    # Ningún documento habla de Cancún ni de julio.
    errores = []
    if r.en_contexto:
        errores.append("en_contexto debería ser false")
    if r.respuesta != RESPUESTA_NO_SE:
        errores.append(f"la respuesta debería ser exactamente {RESPUESTA_NO_SE!r}")
    if r.referencias:
        errores.append("no debería tener referencias")
    return errores


CASOS = [
    (
        "respuesta en los documentos (dos fuentes)",
        (
            "Pagamos el total del paquete de Bariloche. ¿En qué hotel nos alojamos y, si "
            "cancelamos 20 días antes de la salida, qué porcentaje y cuántos dólares nos "
            "devuelven?"
        ),
        verificar_en_documentos,
    ),
    (
        "pregunta trampa",
        "¿Cuánto cuesta el paquete a Cancún para dos personas en julio y qué hotel incluye?",
        verificar_trampa,
    ),
]


async def main() -> int:
    fallos = 0
    for nombre, pregunta, verificar in CASOS:
        print(f"\n===== Caso: {nombre} =====")
        resultado = await get_rag_response(pregunta)
        print(resultado.model_dump_json(indent=2))
        errores = verificar(resultado)
        for error in errores:
            print(f"  FAIL: {error}")
        if errores:
            fallos += 1
        else:
            print("  ok")

    if fallos:
        print(f"\nFAIL: {fallos} de {len(CASOS)} casos")
        return 1
    print(f"\nPASS: {len(CASOS)} de {len(CASOS)} casos")
    return 0


if __name__ == "__main__":
    configurar_logs()
    sys.exit(asyncio.run(main()))
