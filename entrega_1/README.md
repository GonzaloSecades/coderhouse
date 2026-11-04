# LLM Terminal Chat

[English](#english) | [Español](#español)

## English

Async terminal chat that streams answers from OpenAI or Anthropic. At startup, you choose a company, model, and effort level, or use the default option to go straight to the chat.

### Requirements

- Python 3.12
- An OpenAI API key and an Anthropic API key

### Environment variables

Create `entrega_1/.env` from `.env.example`. Never commit `.env`.

| Variable | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Authenticates with OpenAI |
| `ANTHROPIC_API_KEY` | Yes | Authenticates with Anthropic |
| `LLM_PROVIDER` | No | Default provider: `openai` or `anthropic`. If unset, the app uses `openai` |

Both keys must be set, even if you use only one provider. The unused provider's key can be any placeholder text. If either is missing, or `LLM_PROVIDER` has another value, the app stops at startup with a validation error. Other variables in `.env` are ignored.

### Setup

Run from `entrega_1/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env  # then replace the placeholder values
```

If pip reports `Can not perform a '--user' install`, prefix the install command with `PIP_USER=0`.

### Run the streaming test

`test_llm.py` sends one short prompt through `AsyncLLMManager` and prints the answer as it streams. It makes a real API call, so it needs a valid key and uses credits. Run it from `entrega_1/` with `.venv` active.

```bash
python test_llm.py                         # uses LLM_PROVIDER from .env
LLM_PROVIDER=anthropic python test_llm.py  # overrides the provider for this run
```

| Result | Last line of output | Exit code |
|---|---|---|
| Success | `PASS: received <n> text chunks` | `0` |
| API or network error, or no text returned | `FAIL: <reason>` | `1` |

A missing key or invalid `LLM_PROVIDER` stops the script with a validation error before it calls the API, and the exit code is also `1`.

### Run the chat

This also makes real API calls and uses credits.

```bash
python main.py
```

Choose a company, model, and effort level, or press Enter to use the default provider. Type `exit` or press `Ctrl+C` to quit.

To run it without typing, pipe the answers in order: company, model, effort, prompt, `exit`. This example selects Anthropic, `claude-haiku-5-5`, and `low`.

```bash
printf '2\n1\n1\nReply with one word.\nexit\n' | python main.py
```

### Project structure

| File | Purpose |
|---|---|
| `test_llm.py` | Streaming test script: reports `PASS` or `FAIL` with an exit code |
| `main.py` | Terminal interface: menus, prompt loop, conversation history, streamed output |
| `providers.py` | `BaseLLMClient`, the OpenAI and Anthropic clients, and `AsyncLLMManager`, which loads the selected client |
| `schemas.py` | Pydantic models: `ChatMessage`, `ChatRequest`, `ModelResponse` (not used yet) |
| `config.py` | Loads and validates API keys and `LLM_PROVIDER` from `.env` |
| `errors.py` | `LLMError`, the shared error type that `main.py` catches |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for the required variables |

Request flow: `main.py` builds a `ChatRequest` → `AsyncLLMManager` passes it to the selected client → the client translates it and calls the API → text streams back to `main.py`. API errors are raised as `LLMError`.

### Agent notes

- Run commands from `entrega_1/`, because modules import each other by file name.
- Keep SDK-specific code in `providers.py`.
- To add a menu model, edit `MODELS` in `main.py`.
- Anthropic requests never send `temperature`, because the current API rejects it.
- Never print or commit API keys.

---

## Español

Chat de terminal asíncrono que transmite respuestas de OpenAI o Anthropic. Al iniciar, eliges la empresa, el modelo y el nivel de esfuerzo, o usas la opción predeterminada para ir directo al chat.

### Requisitos

- Python 3.12
- Una clave de API de OpenAI y otra de Anthropic

### Variables de entorno

Crea `entrega_1/.env` a partir de `.env.example`. Nunca subas `.env` al repositorio.

| Variable | Obligatoria | Para qué sirve |
|---|---|---|
| `OPENAI_API_KEY` | Sí | Autenticarse en OpenAI |
| `ANTHROPIC_API_KEY` | Sí | Autenticarse en Anthropic |
| `LLM_PROVIDER` | No | Proveedor predeterminado: `openai` o `anthropic`. Si no está definido, se usa `openai` |

Ambas claves deben estar definidas, aunque uses un solo proveedor. La clave del proveedor que no uses puede ser cualquier texto de ejemplo. Si falta alguna, o `LLM_PROVIDER` tiene otro valor, la aplicación se detiene al iniciar con un error de validación. Las demás variables de `.env` se ignoran.

### Instalación

Ejecuta desde `entrega_1/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env  # luego reemplaza los valores de ejemplo
```

Si pip muestra `Can not perform a '--user' install`, antepón `PIP_USER=0` al comando de instalación.

### Ejecutar la prueba de streaming

`test_llm.py` envía un mensaje corto a través de `AsyncLLMManager` y muestra la respuesta a medida que llega. Hace una llamada real a la API, así que necesita una clave válida y consume créditos. Ejecútalo desde `entrega_1/`, con `.venv` activo.

```bash
python test_llm.py                         # usa LLM_PROVIDER de .env
LLM_PROVIDER=anthropic python test_llm.py  # cambia el proveedor solo en esta ejecución
```

| Resultado | Última línea de la salida | Código de salida |
|---|---|---|
| Éxito | `PASS: received <n> text chunks` | `0` |
| Error de la API o de red, o respuesta sin texto | `FAIL: <motivo>` | `1` |

Si falta una clave o `LLM_PROVIDER` no es válido, el script se detiene con un error de validación antes de llamar a la API, y el código de salida también es `1`.

### Ejecutar el chat

También hace llamadas reales a las APIs y consume créditos.

```bash
python main.py
```

Elige la empresa, el modelo y el nivel de esfuerzo, o pulsa Enter para usar el proveedor predeterminado. Escribe `exit` o pulsa `Ctrl+C` para salir.

Para ejecutarlo sin escribir, envía las respuestas en orden: empresa, modelo, esfuerzo, mensaje y `exit`. Este ejemplo selecciona Anthropic, `claude-haiku-5-5` y `low`.

```bash
printf '2\n1\n1\nReply with one word.\nexit\n' | python main.py
```

### Estructura del proyecto

| Archivo | Para qué sirve |
|---|---|
| `test_llm.py` | Script de prueba de streaming: informa `PASS` o `FAIL` con un código de salida |
| `main.py` | Interfaz de terminal: menús, ciclo de mensajes, historial y salida en streaming |
| `providers.py` | `BaseLLMClient`, los clientes de OpenAI y Anthropic, y `AsyncLLMManager`, que carga el cliente elegido |
| `schemas.py` | Modelos de Pydantic: `ChatMessage`, `ChatRequest`, `ModelResponse` (aún sin usar) |
| `config.py` | Carga y valida las claves de API y `LLM_PROVIDER` desde `.env` |
| `errors.py` | `LLMError`, el tipo de error común que captura `main.py` |
| `requirements.txt` | Dependencias de Python |
| `.env.example` | Plantilla con las variables necesarias |

Flujo de un pedido: `main.py` crea un `ChatRequest` → `AsyncLLMManager` lo pasa al cliente elegido → el cliente lo traduce y llama a la API → el texto vuelve en streaming a `main.py`. Los errores de la API se lanzan como `LLMError`.

### Notas para agentes

- Ejecuta los comandos desde `entrega_1/`, porque los módulos se importan entre sí por nombre de archivo.
- Mantén el código específico de cada SDK en `providers.py`.
- Para agregar un modelo al menú, edita `MODELS` en `main.py`.
- Los pedidos a Anthropic nunca envían `temperature`, porque la API actual la rechaza.
- Nunca imprimas ni subas las claves de API.
