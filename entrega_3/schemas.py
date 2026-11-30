# Contratos Pydantic del sistema RAG.
#
#   FragmentoRecuperado -> lo que devuelve el retriever (un chunk + su similitud).
#   RespuestaLLM        -> lo que el LLM debe devolver; lo parsea PydanticOutputParser.
#   RespuestaRAG        -> la salida final de get_rag_response(): texto + referencias.

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LLMProvider = Literal["openai", "anthropic"]

# Respuesta exacta cuando la información no está en los documentos.
RESPUESTA_NO_SE = "No lo sé."


class FragmentoRecuperado(BaseModel):
    """Un chunk de la base vectorial recuperado para una pregunta."""

    id: str = Field(
        description="ID estable del chunk, ej. 'seguro_y_asistencia.md#02'."
    )
    fuente: str = Field(
        description="Nombre del archivo de /data de donde sale el chunk."
    )
    seccion: str = Field(description="Último encabezado del documento antes del chunk.")
    contenido: str
    similitud: float = Field(
        description="Similitud coseno con la pregunta (1 = igual)."
    )


class Evidencia(BaseModel):
    """Extracto literal de un fragmento que respalda la respuesta."""

    model_config = ConfigDict(str_strip_whitespace=True)

    fragmento: str = Field(
        description="ID del fragmento del CONTEXTO, tal como aparece entre corchetes (ej. 'F2')."
    )
    cita: str = Field(
        min_length=8,
        description=(
            "Texto copiado LITERALMENTE de ese fragmento (una oración o una fila de "
            "tabla) que respalda la respuesta. No lo resumas ni lo parafrasees."
        ),
    )


class RespuestaLLM(BaseModel):
    """Salida estructurada que se le pide al LLM."""

    model_config = ConfigDict(str_strip_whitespace=True)

    # Las descripciones viajan en las format_instructions del PydanticOutputParser,
    # así que también funcionan como instrucciones para el modelo.
    en_contexto: bool = Field(
        description=(
            "true si el CONTEXTO contiene la información necesaria para responder la "
            "pregunta; false si no la contiene."
        )
    )
    respuesta: str = Field(
        min_length=1,
        description=(
            "Respuesta en español basada solo en las citas de 'evidencias'. Cada cifra "
            "y cada nombre propio de la respuesta debe aparecer en alguna cita. Si "
            f"en_contexto es false, escribe exactamente '{RESPUESTA_NO_SE}'"
        ),
    )
    evidencias: list[Evidencia] = Field(
        default_factory=list,
        description=(
            "Una o más citas literales que respaldan la respuesta. Lista vacía si "
            "en_contexto es false."
        ),
    )

    # Validación de coherencia: si falla, PydanticOutputParser lanza
    # OutputParserException y la cadena reintenta.
    @model_validator(mode="after")
    def coherencia(self) -> "RespuestaLLM":
        dice_no_se = self.respuesta.lower().startswith(
            RESPUESTA_NO_SE.rstrip(".").lower()
        )
        if self.en_contexto:
            if dice_no_se:
                raise ValueError("en_contexto=true pero la respuesta dice 'No lo sé'")
            if not self.evidencias:
                raise ValueError(
                    "una respuesta basada en el contexto debe incluir al menos una cita"
                )
        else:
            if not dice_no_se:
                raise ValueError(
                    f"en_contexto=false: la respuesta debe ser '{RESPUESTA_NO_SE}'"
                )
            # Abstenerse y a la vez citar evidencia es contradictorio: se rechaza en
            # lugar de descartar las citas en silencio.
            if self.evidencias:
                raise ValueError("en_contexto=false no puede incluir evidencias")
        return self


class Referencia(BaseModel):
    """Fuente que respalda la respuesta final, con las citas verificadas."""

    id: str
    fuente: str
    seccion: str
    similitud: float
    citas: list[str]


class RespuestaRAG(BaseModel):
    """Resultado de get_rag_response(): el texto y las referencias que lo sustentan."""

    pregunta: str
    respuesta: str
    en_contexto: bool
    referencias: list[Referencia]
