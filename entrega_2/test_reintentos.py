# Prueba OFFLINE de la lógica de resiliencia (no llama a ninguna API, no gasta créditos).
#
# Usamos un modelo falso que devuelve respuestas guionadas: primero una salida rota y
# después una válida. Así comprobamos que .with_retry() reintenta y que el validador
# detecta tanto el finish_reason de corte como el JSON que no cumple el esquema.
#
#   python test_reintentos.py

import asyncio
import os
import sys
from typing import Any

# config.py exige las claves al importarse; acá no se usan, así que ponemos valores falsos.
os.environ.setdefault("OPENAI_API_KEY", "offline")
os.environ.setdefault("ANTHROPIC_API_KEY", "offline")

from chain import (
    SalidaIncompletaError,
    SalidaInvalidaError,
    configurar_logs,
    construir_cadena,
)
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from schemas import ExtraccionTecnica

VALIDO = {
    "tecnologias": ["FastAPI", "Redis", "PostgreSQL", "redis"],  # "redis" duplicado
    "nivel_de_criticidad": "alta",
    "resumen_tecnico": "API con caché en Redis; se agota el pool de PostgreSQL.",
}


def respuesta(finish_reason: str, datos: dict | None, error: Exception | None) -> dict:
    """Imita la salida de with_structured_output(include_raw=True)."""
    parsed = ExtraccionTecnica.model_validate(datos) if datos else None
    return {
        "raw": AIMessage(
            content="", response_metadata={"finish_reason": finish_reason}
        ),
        "parsed": parsed,
        "parsing_error": error,
    }


def error_de_esquema() -> ValidationError:
    try:
        ExtraccionTecnica.model_validate({**VALIDO, "tecnologias": []})
    except ValidationError as e:
        return e
    raise AssertionError("debería haber fallado")


class ModeloFalso:
    """Solo implementa lo que usa construir_cadena(): with_structured_output()."""

    def __init__(self, respuestas: list[dict]) -> None:
        self.respuestas = respuestas
        self.llamadas = 0

    def with_structured_output(self, schema: Any, include_raw: bool = False):
        def responder(_: Any) -> dict:
            r = self.respuestas[min(self.llamadas, len(self.respuestas) - 1)]
            self.llamadas += 1
            return r

        return RunnableLambda(responder)


async def caso(nombre: str, respuestas: list[dict], espera_error: type | None) -> bool:
    print(f"\n===== {nombre} =====")
    modelo = ModeloFalso(respuestas)
    cadena = construir_cadena(modelo)  # type: ignore[arg-type]
    try:
        resultado = await cadena.ainvoke({"texto": "texto de prueba"})
        ok = espera_error is None and resultado.tecnologias == [
            "FastAPI",
            "Redis",
            "PostgreSQL",
        ]
        print(resultado.model_dump_json(indent=2))
    except Exception as error:  # noqa: BLE001
        ok = espera_error is not None and isinstance(error, espera_error)
        print(f"Error final: {type(error).__name__}: {error}")
    print(f"Llamadas al modelo: {modelo.llamadas} -> {'OK' if ok else 'FALLÓ'}")
    return ok


async def main() -> int:
    configurar_logs()
    resultados = [
        await caso(
            "Truncado por tokens y luego OK",
            [respuesta("length", None, None), respuesta("stop", VALIDO, None)],
            None,
        ),
        await caso(
            "JSON que no cumple el esquema y luego OK",
            [
                respuesta("stop", None, error_de_esquema()),
                respuesta("stop", VALIDO, None),
            ],
            None,
        ),
        await caso(
            "Siempre truncado: se agotan los 3 intentos",
            [respuesta("max_tokens", None, None)],
            SalidaIncompletaError,
        ),
        await caso(
            "Sin salida estructurada: se agotan los intentos",
            [respuesta("stop", None, None)],
            SalidaInvalidaError,
        ),
    ]
    print(
        f"\n{'PASS' if all(resultados) else 'FAIL'}: {sum(resultados)}/{len(resultados)}"
    )
    return 0 if all(resultados) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
