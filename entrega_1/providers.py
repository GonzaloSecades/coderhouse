# Este archivo conecta nuestra aplicación con OpenAI y Anthropic, y hace que ambas se usen igual.

# "ABC" nos deja crear una clase que sirve de plantilla para otras clases.
# "abstractmethod" marca los métodos que cada clase hija está obligada a escribir.
from abc import ABC, abstractmethod

# "AsyncIterator" describe algo que entrega datos de a poco y sin bloquear el programa.
# Lo usamos para decir que la respuesta llega en pedacitos de texto.
from collections.abc import AsyncIterator

# "Any" significa "cualquier tipo de dato".
# Lo necesitamos porque los parámetros de la API mezclan textos, números y listas.
from typing import Any

# Traemos la librería oficial de Anthropic para poder hablar con su API.
import anthropic

# Traemos "httpx2", la librería de conexiones que usa Anthropic por dentro.
# La necesitamos para detectar cuando la conexión se corta a mitad de una respuesta.
import httpx2

# Traemos la librería oficial de OpenAI para poder hablar con su API.
import openai

# "ChatCompletionChunk" es la forma que tiene cada pedacito de respuesta de OpenAI.
# Ayuda a VS Code a saber qué datos trae cada pedacito.
from openai.types.chat import ChatCompletionChunk

# Traemos "settings" para obtener las claves de API, que vienen del archivo ".env".
from config import settings

# Traemos nuestro error propio, para que todos los proveedores fallen de la misma manera.
from errors import LLMError

# Traemos el molde del pedido, para que ambos proveedores reciban los mismos datos.
# "LLMProvider" indica qué nombres de proveedor son válidos.
from schemas import ChatRequest, LLMProvider


# Esta clase es la plantilla que deben seguir todos los proveedores.
# Al heredar de "ABC", no se puede usar directamente: es solo un modelo a copiar.
class BaseLLMClient(ABC):
    # "@abstractmethod" obliga a cada proveedor a escribir su propio "generate".
    @abstractmethod
    # "generate" recibe un pedido y entrega la respuesta en pedacitos de texto.
    async def generate(self, request: ChatRequest) -> AsyncIterator[str]:
        # Si alguien llegara a ejecutar esta versión, avisamos que falta escribirla.
        raise NotImplementedError
        # Esta línea nunca se ejecuta, pero hace que este método sea del mismo tipo que los reales.
        yield


# Esta clase es el proveedor de OpenAI y sigue la plantilla "BaseLLMClient".
class OpenAiClient(BaseLLMClient):
    # "__init__" se ejecuta una vez, al crear el objeto, para dejarlo listo.
    def __init__(self) -> None:
        # Creamos el cliente asíncrono de OpenAI y lo guardamos para reutilizarlo.
        # El "_" de "_client" indica que es para usarlo dentro de esta clase.
        self._client = openai.AsyncOpenAI(
            # Le damos la clave real, que "get_secret_value" saca de su caja protegida.
            api_key=settings.openai_api_key.get_secret_value()
        )

    # Esta es la versión de "generate" para OpenAI: pide la respuesta y la entrega de a poco.
    async def generate(self, request: ChatRequest) -> AsyncIterator[str]:
        # "params" es un diccionario con todos los datos que le enviaremos a OpenAI.
        params: dict[str, Any] = {
            # Indicamos qué modelo de IA queremos usar.
            "model": request.model,
            # Convertimos cada "ChatMessage" en un diccionario, que es lo que espera la librería.
            "messages": [message.model_dump() for message in request.messages],
            # Este es el límite de largo de la respuesta, con el nombre que usa OpenAI.
            "max_completion_tokens": request.max_tokens,
        }
        # Revisamos si el pedido trae temperatura, porque es opcional.
        if request.temperature is not None:
            # Si la trae, la agregamos a los datos que enviaremos.
            params["temperature"] = request.temperature
        # Revisamos si el pedido trae textos de parada, porque también son opcionales.
        if request.stop is not None:
            # Si los trae, los agregamos con el nombre "stop", que es el que usa OpenAI.
            params["stop"] = request.stop
        if request.effort is not None:
            params["reasoning_effort"] = request.effort

        # "try" significa: intenta hacer esto, y si algo falla, salta a los "except" de abajo.
        try:
            # Hacemos la llamada a OpenAI, y "await" espera sin bloquear el programa.
            # "**params" reparte el diccionario como parámetros y "stream=True" pide la respuesta de a poco.
            stream: AsyncIterator[
                ChatCompletionChunk
            ] = await self._client.chat.completions.create(**params, stream=True)
            # Recorremos cada pedacito de la respuesta a medida que va llegando.
            async for chunk in stream:
                # Algunos pedacitos no traen texto, así que primero comprobamos que sí tenga.
                if chunk.choices and chunk.choices[0].delta.content:
                    # "yield" entrega este texto enseguida a quien llamó y luego sigue con el próximo.
                    yield chunk.choices[0].delta.content
        # Este error ocurre cuando la clave de API es incorrecta.
        except openai.AuthenticationError as e:
            # Lo convertimos en nuestro error; "from e" conserva el error original para investigarlo.
            raise LLMError("openai", "Invalid API key") from e
        # Este error ocurre cuando hacemos demasiados pedidos o se acabó la cuota.
        except openai.RateLimitError as e:
            # "retryable=True" indica que quizás funcione si se intenta más tarde.
            raise LLMError("openai", "Rate limit reached", retryable=True) from e
        # Este error ocurre cuando falla la conexión o el pedido tarda demasiado.
        except openai.APIConnectionError as e:
            # Creamos nuestro error en varias líneas, porque no entra en una sola.
            raise LLMError(
                # Indicamos el proveedor, el problema y que se puede reintentar.
                "openai",
                "Connection failed or timed out",
                retryable=True,
            ) from e  # "from e" conserva aquí el error original.
        # Este error ocurre cuando la API responde con cualquier otro código de error.
        except openai.APIStatusError as e:
            # Creamos nuestro error con los detalles que nos devolvió la API.
            raise LLMError(
                # Indicamos qué proveedor falló.
                "openai",
                # Incluimos el código y el mensaje para entender qué pasó.
                f"API error {e.status_code}: {e.message}",
                # Los códigos 500 o mayores son fallas del servidor, y reintentar puede ayudar.
                retryable=e.status_code >= 500,
            ) from e  # "from e" conserva aquí el error original.
        # Este es el último recurso: atrapa otros errores de OpenAI, como uno a mitad de respuesta.
        except openai.APIError as e:
            # Lo convertimos en nuestro error usando el mensaje original.
            raise LLMError("openai", e.message) from e


# Esta clase es el proveedor de Anthropic y sigue la misma plantilla "BaseLLMClient".
class AnthropicClient(BaseLLMClient):
    # "__init__" se ejecuta una vez, al crear el objeto, para dejarlo listo.
    def __init__(self) -> None:
        # Creamos el cliente asíncrono de Anthropic y lo guardamos para reutilizarlo.
        self._client = anthropic.AsyncAnthropic(
            # Le damos la clave real, que "get_secret_value" saca de su caja protegida.
            api_key=settings.anthropic_api_key.get_secret_value()
        )

    # Esta es la versión de "generate" para Anthropic: pide la respuesta y la entrega de a poco.
    async def generate(self, request: ChatRequest) -> AsyncIterator[str]:
        # Unimos el texto de los mensajes "system", dejando una línea en blanco entre ellos.
        system = "\n\n".join(
            # Anthropic los recibe aparte, así que aquí tomamos solo esos mensajes.
            message.content
            for message in request.messages
            if message.role == "system"
        )
        # "params" es un diccionario con todos los datos que le enviaremos a Anthropic.
        params: dict[str, Any] = {
            # Indicamos qué modelo de IA queremos usar.
            "model": request.model,
            # Armamos la lista de mensajes que le enviaremos.
            "messages": [
                # Convertimos cada mensaje en un diccionario, que es lo que espera la librería.
                message.model_dump()
                # Repetimos esto para cada mensaje del pedido.
                for message in request.messages
                # Dejamos fuera los "system", porque ya los juntamos arriba.
                if message.role != "system"
            ],
            # Este límite es obligatorio en Anthropic y controla el largo de la respuesta.
            "max_tokens": request.max_tokens,
        }
        # Revisamos si hay texto de sistema, porque un pedido puede no traerlo.
        if system:
            # Si existe, lo enviamos en su propio parámetro "system".
            params["system"] = system
        # Revisamos si el pedido trae textos de parada, porque son opcionales.
        if request.stop is not None:
            # Anthropic los llama "stop_sequences", así que usamos ese nombre.
            params["stop_sequences"] = request.stop
        if request.effort is not None:
            params["output_config"] = {"effort": request.effort}

        # Nota: no enviamos "temperature" porque la API actual de Anthropic ya no la acepta.
        # "try" significa: intenta hacer esto, y si algo falla, salta a los "except" de abajo.
        try:
            # Abrimos la respuesta en vivo, y "async with" se encarga de cerrarla al terminar.
            async with self._client.messages.stream(**params) as stream:
                # "text_stream" nos entrega directamente los pedacitos de texto.
                async for text in stream.text_stream:
                    # "yield" entrega este texto enseguida a quien llamó y luego sigue con el próximo.
                    yield text
        # Este error ocurre cuando la clave de API es incorrecta.
        except anthropic.AuthenticationError as e:
            # Lo convertimos en nuestro error; "from e" conserva el error original para investigarlo.
            raise LLMError("anthropic", "Invalid API key") from e
        # Este error ocurre cuando hacemos demasiados pedidos o se acabó la cuota.
        except anthropic.RateLimitError as e:
            # "retryable=True" indica que quizás funcione si se intenta más tarde.
            raise LLMError("anthropic", "Rate limit reached", retryable=True) from e
        # Este error ocurre cuando falla la conexión o el pedido tarda demasiado.
        except anthropic.APIConnectionError as e:
            # Creamos nuestro error en varias líneas, porque no entra en una sola.
            raise LLMError(
                # Indicamos el proveedor, el problema y que se puede reintentar.
                "anthropic",
                "Connection failed or timed out",
                retryable=True,
            ) from e  # "from e" conserva aquí el error original.
        # Este error ocurre cuando la API responde con cualquier otro código de error.
        except anthropic.APIStatusError as e:
            # Creamos nuestro error con los detalles que nos devolvió la API.
            raise LLMError(
                # Indicamos qué proveedor falló.
                "anthropic",
                # Incluimos el código y el mensaje para entender qué pasó.
                f"API error {e.status_code}: {e.message}",
                # Los códigos 500 o mayores son fallas del servidor, y reintentar puede ayudar.
                retryable=e.status_code >= 500,
            ) from e  # "from e" conserva aquí el error original.
        # Este es el último recurso: atrapa otros errores de Anthropic, como uno a mitad de respuesta.
        except anthropic.APIError as e:
            # Lo convertimos en nuestro error usando el mensaje original.
            raise LLMError("anthropic", e.message) from e
        # Este error ocurre si la conexión se corta mientras el texto va llegando.
        # La librería de Anthropic no lo convierte en uno de sus errores, así que lo atrapamos aquí.
        except httpx2.TransportError as e:
            # Lo convertimos en nuestro error; "retryable=True" indica que reintentar puede funcionar.
            raise LLMError(
                # Indicamos el proveedor, el problema y que se puede reintentar.
                "anthropic",
                "Connection lost during the response",
                retryable=True,
            ) from e  # "from e" conserva aquí el error original.


# Esta clase elige y carga el proveedor correcto, para que el resto de la aplicación no tenga que hacerlo.
class AsyncLLMManager:
    # "__init__" prepara el administrador; "provider" es opcional porque puede venir de la configuración.
    def __init__(self, provider: LLMProvider | None = None) -> None:
        # Usamos el proveedor recibido, y si no hay ninguno, el de "LLM_PROVIDER".
        self.provider: LLMProvider = provider or settings.llm_provider
        # Creamos únicamente el cliente del proveedor elegido.
        self._client: BaseLLMClient = (
            # Si el proveedor es "openai", usamos su cliente.
            OpenAiClient()
            if self.provider == "openai"
            # En cualquier otro caso, el único proveedor posible es Anthropic.
            else AnthropicClient()
        )

    # "generate" le pide la respuesta al cliente elegido y la entrega de a poco.
    async def generate(self, request: ChatRequest) -> AsyncIterator[str]:
        # Recorremos cada pedacito de texto a medida que el cliente lo entrega.
        async for text in self._client.generate(request):
            # "yield" pasa cada pedacito enseguida a quien llamó a este método.
            yield text


# Resumen: cada proveedor traduce el mismo "ChatRequest" al formato de su API, entrega el texto
# de a poco con "generate" y convierte sus fallas en "LLMError". "AsyncLLMManager" elige cuál
# usar según el menú o "LLM_PROVIDER", así que "main.py" no necesita conocer a los clientes.
