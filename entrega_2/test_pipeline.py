# Mini-script de prueba asíncrono: ejecuta el pipeline REAL contra la API (consume créditos).
#
#   python test_pipeline.py              # 3 ejemplos (log, arquitectura, texto ambiguo)
#   python test_pipeline.py --truncado   # además, fuerza max_tokens muy bajo para ver
#                                        # cómo se detecta el finish_reason y se reintenta
#
# Exit code 0 si todos los casos esperados pasan, 1 si alguno falla.

import asyncio
import sys

from chain import (
    SalidaIncompletaError,
    SalidaInvalidaError,
    configurar_logs,
    construir_cadena,
    crear_modelo,
    process_text,
)

CASOS = {
    "log de error": (
        "2026-11-17 03:12:44 ERROR [orders-service] psycopg2.OperationalError: "
        "FATAL: remaining connection slots are reserved for non-replication superuser "
        "connections. Kubernetes reinició 4 pods de la API (FastAPI + Uvicorn) en 10 min. "
        "Celery workers con RabbitMQ acumulan 12k tareas pendientes. Los clientes reciben 502."
    ),
    "arquitectura": (
        "El frontend en React consume una API GraphQL hecha con Node.js y Apollo Server. "
        "Los datos viven en MongoDB Atlas y las imágenes en Amazon S3, servidas por "
        "CloudFront. El deploy se hace con GitHub Actions hacia AWS ECS."
    ),
    # Prueba de estrés: texto ambiguo, sin tecnologías obvias ni gravedad clara.
    "texto ambiguo": (
        "A veces anda lento, sobre todo a la tarde. El de infra dice que es la base, "
        "el de backend dice que es el cache. Nadie se quejó todavía."
    ),
}


async def correr_casos() -> int:
    fallos = 0
    for nombre, texto in CASOS.items():
        print(f"\n===== Caso: {nombre} =====")
        try:
            resultado = await process_text(texto)
        except (SalidaIncompletaError, SalidaInvalidaError) as error:
            print(f"FAIL: {type(error).__name__}: {error}")
            fallos += 1
            continue
        print(resultado.model_dump_json(indent=2))
    return fallos


async def correr_truncado() -> None:
    """Con max_tokens=20 el JSON nunca entra: se esperan 3 intentos y luego el error."""
    print("\n===== Caso: truncado forzado (max_tokens=20) =====")
    cadena = construir_cadena(crear_modelo(max_tokens=20))
    try:
        await cadena.ainvoke({"texto": CASOS["arquitectura"]})
        print("Inesperado: el modelo respondió completo con 20 tokens")
    except (SalidaIncompletaError, SalidaInvalidaError) as error:
        print(f"OK (esperado): el pipeline detectó la salida rota -> {error}")


async def main() -> int:
    configurar_logs()
    fallos = await correr_casos()
    if "--truncado" in sys.argv:
        await correr_truncado()
    print(
        f"\n{'PASS' if fallos == 0 else 'FAIL'}: {len(CASOS) - fallos}/{len(CASOS)} casos OK"
    )
    return 0 if fallos == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
