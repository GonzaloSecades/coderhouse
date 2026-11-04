# Traemos "Literal" de la caja de herramientas de Python, llamada "typing".
# Sirve para decir: "aquí solo valen estas palabras exactas y ninguna otra".
from typing import Literal

# Traemos cuatro herramientas de Pydantic, una librería que revisa nuestros datos.
# "BaseModel" es el molde para crear modelos y "Field" nos deja poner reglas extra.
# "ConfigDict" guarda reglas para todo el molde y "computed_field" crea datos calculados.
from pydantic import BaseModel, ConfigDict, Field, computed_field

# "Effort" es un nombre corto para los niveles de esfuerzo que aceptamos.
Effort = Literal["low", "medium", "high"]
# "LLMProvider" es un nombre corto para las empresas de IA que sabemos usar.
LLMProvider = Literal["openai", "anthropic"]


# Creamos un molde llamado "ChatMessage": representa un mensaje de una conversación.
# Al poner "(BaseModel)", nuestro molde aprende a revisar sus datos él solo.
class ChatMessage(BaseModel):
    # "model_config" guarda las reglas generales que sigue todo este molde.
    # "str_strip_whitespace=True" borra los espacios del principio y del final del texto,
    # así un mensaje hecho solo de espacios queda vacío y se rechaza.
    # "extra='forbid'" prohíbe datos desconocidos, así detectamos errores como escribir "contnet".
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    # "role" dice quién habla: el sistema, el usuario o el asistente.
    # Solo vale una de esas tres palabras, así un error como "usuario" se detecta enseguida.
    role: Literal["system", "user", "assistant"]
    # "content" es lo que dice el mensaje, y "str" significa que debe ser texto.
    # "min_length=1" pide al menos una letra, porque un mensaje vacío no le sirve a nadie.
    content: str = Field(min_length=1)


# Creamos otro molde llamado "ModelResponse": representa la respuesta de la IA.
# Así las respuestas de OpenAI y de Anthropic tienen siempre la misma forma.
class ModelResponse(BaseModel):
    # "content" es el texto que nos contestó la IA.
    # Es lo más importante: ¡es la respuesta que queríamos recibir!
    content: str
    # "providers" dice qué empresa nos contestó: "openai" o "anthropic".
    # Nos sirve para saber de dónde vino la respuesta y poder comparar.
    providers: Literal["openai", "anthropic"]
    # "model" es el nombre exacto de la IA que contestó, escrito como texto.
    # Es útil porque cada empresa tiene varios modelos diferentes.
    model: str
    # "input_tokens" cuenta cuántos pedacitos de texto (tokens) le enviamos a la IA.
    # "int" pide un número entero y "ge=0" no deja que sea negativo; esto ayuda a calcular el costo.
    input_tokens: int = Field(ge=0)
    # "output_tokens" cuenta cuántos pedacitos de texto (tokens) nos devolvió la IA.
    # También debe ser un entero desde 0, porque no se puede contestar "menos dos" pedacitos.
    output_tokens: int = Field(ge=0)
    # "finish_reason" es el motivo por el que la IA dejó de escribir, guardado como texto.
    # Nos avisa, por ejemplo, si la respuesta quedó cortada porque se acabó el límite de tokens.
    finish_reason: str
    # "latency_ms" es cuánto tardó la respuesta, medido en milisegundos.
    # "float" permite decimales y "ge=0" impide tiempos negativos; sirve para comparar velocidades.
    latency_ms: float = Field(ge=0)

    # "@computed_field" hace que este dato calculado también aparezca al exportar el modelo.
    # Por eso "total_tokens" se incluye cuando usamos "model_dump()".
    @computed_field
    # "@property" nos deja escribir "respuesta.total_tokens", sin paréntesis, como un dato normal.
    @property
    # "def" crea una función llamada "total_tokens", y "self" es esta misma respuesta.
    # "-> int" avisa que el resultado será un número entero.
    def total_tokens(self) -> int:
        # "return" entrega el resultado: los tokens enviados más los tokens recibidos.
        # Al calcularlo siempre aquí, el total nunca queda desactualizado ni mal sumado.
        return self.input_tokens + self.output_tokens


# Creamos el molde "ChatRequest": es el pedido completo que le haremos a la IA.
# Juntamos los mensajes y los ajustes porque los ajustes valen para toda la llamada.
class ChatRequest(BaseModel):
    # "extra='forbid'" prohíbe datos desconocidos dentro del pedido.
    # Así, si escribimos mal un ajuste como "max_token", recibimos un error en vez de ignorarlo.
    model_config = ConfigDict(extra="forbid")

    # "messages" es la lista de mensajes de la conversación, y cada uno usa el molde "ChatMessage".
    # "min_length=1" exige al menos un mensaje, porque sin mensajes la IA no sabe qué contestar.
    messages: list[ChatMessage] = Field(min_length=1)
    # "model" es el nombre de la IA que queremos usar, escrito como texto.
    # "min_length=1" impide dejarlo vacío, porque la API necesita saber qué modelo usar.
    model: str = Field(min_length=1)
    # "max_tokens" es el límite de pedacitos de texto que la IA puede escribir en su respuesta.
    # Si no lo indicamos vale 1024, y "gt=0" exige que sea mayor que cero; así controlamos el gasto.
    max_tokens: int = Field(default=1024, gt=0)
    # "temperature" controla qué tan variadas son las respuestas: menos es más predecible.
    # Es opcional ("None" significa "sin valor"), va de 0 a 2 y solo la enviaremos a OpenAI,
    # porque la API actual de Anthropic ya no la acepta.
    temperature: float | None = Field(default=None, ge=0, le=2)
    # "stop" es una lista opcional de textos que hacen que la IA deje de escribir al generarlos.
    # Por defecto es "None", así que la IA no tiene ningún texto de parada especial.
    stop: list[str] | None = None
    effort: Effort | None = None
