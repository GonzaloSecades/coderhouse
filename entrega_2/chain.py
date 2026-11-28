# Pipeline de Extracción de Entidades Técnicas.
#
# Flujo:  texto -> ChatPromptTemplate -> LLM.with_structured_output(Schema) -> validación
#         (finish_reason + Pydantic) -> ExtraccionTecnica
#
# La parte "LLM + validación" va envuelta en .with_retry(): si el modelo corta la respuesta
# por falta de tokens o devuelve un JSON que no cumple el esquema, se vuelve a intentar.

import asyncio
import logging
import sys
from typing import Any

import anthropic
import openai
from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from config import settings
from schemas import ExtraccionTecnica, LLMProvider

logger = logging.getLogger("pipeline")

# --- Configuración del modelo (reutiliza los modelos de la Entrega 1) ---------------------

DEFAULT_MODELS: dict[LLMProvider, str] = {
    "openai": "gpt-5.4",
    "anthropic": "claude-haiku-5-5",
}
# Límite de tokens de la respuesta. Con 2000 sobra para este esquema; si se baja mucho,
# el modelo corta la respuesta y lo detectamos con el finish_reason.
MAX_TOKENS = 2000
# Intentos totales (1 original + 2 reintentos).
MAX_INTENTOS = 3


# --- Errores propios ----------------------------------------------------------------------


class SalidaIncompletaError(Exception):
    """El LLM cortó la respuesta (finish_reason = length / max_tokens)."""


class SalidaInvalidaError(Exception):
    """El LLM respondió, pero el JSON está mal formado o no cumple el esquema."""


# Errores ante los que vale la pena reintentar: salida rota/incompleta y fallas transitorias
# de red o de cuota. Una clave inválida o un error 400 NO se reintentan: fallarían igual.
ERRORES_REINTENTABLES: tuple[type[BaseException], ...] = (
    SalidaIncompletaError,
    SalidaInvalidaError,
    OutputParserException,
    ValidationError,
    openai.APIConnectionError,
    openai.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
)


# --- Prompt Template ----------------------------------------------------------------------

# Instrucciones de formato separadas del prompt: se inyectan como variable, así se pueden
# cambiar sin tocar el template. (Sin llaves "{}" para que no se confundan con variables.)
INSTRUCCIONES_FORMATO = """\
- tecnologias: lista NO vacía con las tecnologías mencionadas explícitamente en el texto \
(lenguajes, frameworks, bases de datos, colas, nubes, herramientas). Usa el nombre oficial \
y no repitas. No inventes tecnologías que no aparezcan.
- nivel_de_criticidad: exactamente uno de "baja", "media" o "alta".
  * alta: caída del servicio, pérdida o corrupción de datos, fallo de seguridad, \
impacto directo en producción.
  * media: degradación de rendimiento, errores intermitentes, riesgo futuro.
  * baja: descripción informativa, sin impacto.
- resumen_tecnico: una o dos oraciones en español (máximo 400 caracteres) con el problema \
o la arquitectura y, si existe, el cuello de botella o causa raíz."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Eres un ingeniero de software senior especializado en análisis de "
                "arquitecturas y diagnóstico de incidentes. Tu tarea es extraer información "
                "técnica estructurada del texto que te pase el usuario.\n\n"
                "Reglas de formato:\n{instrucciones_formato}\n\n"
                "Si el texto es ambiguo, elige la criticidad más razonable según la evidencia "
                "y menciona la ambigüedad en el resumen."
            ),
        ),
        ("human", "Texto a analizar:\n<texto>\n{texto}\n</texto>"),
    ]
).partial(instrucciones_formato=INSTRUCCIONES_FORMATO)


# --- Cliente LLM --------------------------------------------------------------------------


def crear_modelo(
    provider: LLMProvider | None = None, max_tokens: int = MAX_TOKENS
) -> BaseChatModel:
    """Crea el cliente de chat de LangChain para el proveedor elegido."""
    provider = provider or settings.llm_provider
    model = DEFAULT_MODELS[provider]
    logger.info(
        "Proveedor: %s | Modelo: %s | max_tokens: %d", provider, model, max_tokens
    )

    if provider == "openai":
        return ChatOpenAI(
            model=model,
            api_key=settings.openai_api_key,
            max_tokens=max_tokens,  # pyright: ignore[reportCallIssue]
            reasoning_effort="low",
        )
    # Igual que en la Entrega 1, no enviamos "temperature" a Anthropic.
    return ChatAnthropic(  # pyright: ignore[reportCallIssue]
        model=model,  # pyright: ignore[reportCallIssue]
        api_key=settings.anthropic_api_key,
        max_tokens=max_tokens,  # pyright: ignore[reportCallIssue]
    )


# --- Validación (finish_reason + Pydantic) ------------------------------------------------


def _finish_reason(mensaje: AIMessage) -> str | None:
    """Devuelve el motivo de corte, sin importar el proveedor ni la API usada."""
    meta = mensaje.response_metadata
    incompleto = meta.get("incomplete_details")  # Responses API de OpenAI
    if isinstance(incompleto, dict) and incompleto.get("reason"):
        return incompleto["reason"]
    # OpenAI (Chat Completions) usa "finish_reason"; Anthropic usa "stop_reason".
    return meta.get("finish_reason") or meta.get("stop_reason")


MOTIVOS_TRUNCADO = {"length", "max_tokens", "max_output_tokens"}


def validar_salida(salida: dict[str, Any]) -> ExtraccionTecnica:
    """Revisa la salida cruda de with_structured_output(include_raw=True).

    "salida" trae tres claves:
      raw            -> el AIMessage original (con response_metadata y tokens)
      parsed         -> el objeto ExtraccionTecnica, o None si no se pudo construir
      parsing_error  -> la excepción de parseo/validación, o None
    """
    raw: AIMessage = salida["raw"]
    motivo = _finish_reason(raw)
    tokens = (raw.usage_metadata or {}).get("output_tokens")
    logger.info(
        "Respuesta recibida | finish_reason=%s | output_tokens=%s", motivo, tokens
    )

    # 1) Antes de transformar nada, chequeamos si el modelo cortó por falta de tokens.
    #    Un JSON truncado puede incluso parsear "por casualidad" con campos faltantes.
    if motivo in MOTIVOS_TRUNCADO:
        logger.warning(
            "Salida INCOMPLETA (finish_reason=%s) -> reintento si quedan intentos",
            motivo,
        )
        raise SalidaIncompletaError(
            f"respuesta cortada por límite de tokens ({motivo})"
        )

    # 2) JSON mal formado o que no cumple el esquema Pydantic.
    if salida["parsing_error"] is not None:
        error = salida["parsing_error"]
        logger.warning(
            "Validación FALLIDA: %s -> reintento si quedan intentos", _resumir(error)
        )
        raise SalidaInvalidaError(str(error)) from error

    # 3) El modelo respondió sin llamar a la herramienta / sin JSON.
    parsed = salida["parsed"]
    if parsed is None:
        logger.warning(
            "El modelo no devolvió un objeto estructurado -> reintento si quedan intentos"
        )
        raise SalidaInvalidaError("el modelo no devolvió salida estructurada")

    # Por si el proveedor devolvió un dict en vez del modelo, lo validamos explícitamente.
    resultado = ExtraccionTecnica.model_validate(parsed)
    logger.info(
        "Validación OK: %d tecnologías, criticidad=%s",
        len(resultado.tecnologias),
        resultado.nivel_de_criticidad.value,
    )
    return resultado


def _resumir(error: BaseException) -> str:
    """Primera línea del error, para que el log sea legible."""
    texto = str(error).strip().splitlines()
    return f"{type(error).__name__}: {texto[0] if texto else ''}"


def _log_llamada(entrada: Any) -> Any:
    # Este paso está DENTRO del bloque con reintentos: si ves este log varias veces
    # para un mismo texto, es que hubo reintentos.
    logger.info("Llamando al LLM...")
    return entrada


# --- Cadena LCEL --------------------------------------------------------------------------


def construir_cadena(
    modelo: BaseChatModel | None = None, max_intentos: int = MAX_INTENTOS
) -> Runnable[dict[str, str], ExtraccionTecnica]:
    """Arma: prompt | (modelo.with_structured_output(Schema) | validación).with_retry()."""
    modelo = modelo or crear_modelo()

    # include_raw=True: en lugar de lanzar la excepción adentro, nos devuelve el mensaje
    # crudo + el error. Así podemos mirar el finish_reason antes de usar el objeto.
    estructurado = modelo.with_structured_output(ExtraccionTecnica, include_raw=True)

    llm_validado = (
        RunnableLambda(_log_llamada) | estructurado | RunnableLambda(validar_salida)
    ).with_retry(
        retry_if_exception_type=ERRORES_REINTENTABLES,
        stop_after_attempt=max_intentos,
        wait_exponential_jitter=True,  # espera creciente entre intentos (1s, 2s, ...)
    )

    # El prompt queda fuera del retry: formatear el template no falla de forma transitoria.
    return PROMPT | llm_validado


# Se crea al primer uso, así importar este módulo no exige tener las claves configuradas.
_cadena: Runnable[dict[str, str], ExtraccionTecnica] | None = None


def _obtener_cadena() -> Runnable[dict[str, str], ExtraccionTecnica]:
    global _cadena
    if _cadena is None:
        _cadena = construir_cadena()
    return _cadena


async def process_text(text: str) -> ExtraccionTecnica:
    """Extrae entidades técnicas de un texto y devuelve un objeto validado.

    Lanza SalidaIncompletaError / SalidaInvalidaError si se agotan los reintentos.
    """
    if not text or not text.strip():
        raise ValueError("el texto de entrada está vacío")

    logger.info("Procesando texto (%d caracteres)", len(text))
    try:
        resultado = await _obtener_cadena().ainvoke({"texto": text.strip()})
    except ERRORES_REINTENTABLES as error:
        logger.error("Se agotaron los %d intentos: %s", MAX_INTENTOS, _resumir(error))
        raise
    logger.info("Pipeline completado")
    return resultado


def configurar_logs(nivel: int = logging.INFO) -> None:
    """Formato de logs legible; silencia el ruido de las librerías HTTP."""
    logging.basicConfig(
        level=nivel,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,  # mismo canal que los print(), así no se mezclan
    )
    for ruidoso in ("httpx", "httpcore", "openai", "anthropic"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)


if __name__ == "__main__":
    configurar_logs()
    ejemplo = (
        "Nuestra API en FastAPI usa Redis como caché y PostgreSQL para persistencia. "
        "Desde ayer, con más de 500 usuarios concurrentes, el pool de conexiones a "
        "Postgres se agota y las requests devuelven 503."
    )
    print(asyncio.run(process_text(ejemplo)).model_dump_json(indent=2))
