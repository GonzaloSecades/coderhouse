# Pre-entrega 2: Pipeline de extracción de entidades técnicas

Recibe un texto sin procesar (un log de error o una descripción de arquitectura) y devuelve un objeto **validado con Pydantic** que tiene las tecnologías mencionadas, el nivel de criticidad y un resumen técnico.

```
texto ─► ChatPromptTemplate ─► LLM.with_structured_output(ExtraccionTecnica) ─► validación ─► objeto
                               └──────────── .with_retry(3 intentos) ───────────────┘
```

## Archivos

| Archivo | Contenido |
|---|---|
| `schemas.py` | Contrato Pydantic `ExtraccionTecnica` y enum `NivelCriticidad` (`baja`, `media`, `alta`) |
| `chain.py` | Cliente LLM, `ChatPromptTemplate`, cadena LCEL con `.with_retry()` y la función async `process_text()` |
| `config.py` | Lee las claves y el proveedor del `.env` (mismo patrón que la Entrega 1) |
| `test_pipeline.py` | Mini-script async que llama a la API real con 3 ejemplos (incluye un texto ambiguo) |
| `test_reintentos.py` | Prueba offline de los reintentos con un modelo falso. No usa la API ni gasta créditos |

## Diseño

**Esquema (`schemas.py`)**
- `tecnologias: list[str]` tiene `min_length=1`. Un validador quita espacios, entradas vacías y duplicados sin distinguir mayúsculas (`"Redis"` y `"redis"` cuentan como una sola). Si la lista queda vacía, la validación falla.
- `nivel_de_criticidad: NivelCriticidad` es un enum cerrado: cualquier otro valor se rechaza.
- `resumen_tecnico: str` debe tener entre 20 y 400 caracteres.
- `extra="forbid"`: los campos que no están en el esquema se rechazan.
- Las `description` de cada campo viajan en el JSON Schema que recibe el LLM.

**Prompt template**: `ChatPromptTemplate` con dos variables, `{texto}` y `{instrucciones_formato}`. Las instrucciones de formato se inyectan con `.partial()`, así se pueden cambiar sin tocar el template. No hay f-strings dentro de la cadena.

**Cadena LCEL (`chain.py`)**

```python
estructurado = modelo.with_structured_output(ExtraccionTecnica, include_raw=True)
llm_validado = (log | estructurado | RunnableLambda(validar_salida)).with_retry(
    retry_if_exception_type=ERRORES_REINTENTABLES, stop_after_attempt=3
)
cadena = PROMPT | llm_validado
```

**Resiliencia**
- `include_raw=True` devuelve el `AIMessage` crudo junto al objeto parseado. Así, `validar_salida` revisa el **`finish_reason`** *antes* de usar el objeto: si vale `length` o `max_tokens` (o `incomplete_details.reason = max_output_tokens` en la Responses API de OpenAI), lanza `SalidaIncompletaError`.
- Si el JSON está mal formado o no cumple el esquema (`parsing_error`), o si el modelo no devolvió ningún objeto, lanza `SalidaInvalidaError`.
- `.with_retry()` reintenta ante esos errores y ante fallas transitorias de red o de rate limit, con espera exponencial. En total son 3 intentos. Una clave inválida o un error 400 no se reintentan.
- Si se agotan los intentos, `process_text()` registra el error en el log y lo vuelve a lanzar.

**Logs**: cada intento escribe `Llamando al LLM...`, el `finish_reason` con los tokens de salida, y `Validación OK` o el motivo del fallo. Si `Llamando al LLM...` aparece varias veces para un mismo texto, hubo reintentos.

## Instalación

Requiere Python 3.12. Ejecutá todo desde `entrega_2/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env   # y reemplazá las claves
```

| Variable | Obligatoria | Uso |
|---|---|---|
| `OPENAI_API_KEY` | Sí | Clave de OpenAI |
| `ANTHROPIC_API_KEY` | Sí | Clave de Anthropic (si no la usás, cualquier texto sirve) |
| `LLM_PROVIDER` | No | `openai` (por defecto) o `anthropic` |

Modelos: `gpt-5.4` para OpenAI y `claude-haiku-5-5` para Anthropic. Se cambian en `DEFAULT_MODELS` dentro de `chain.py`.

## Uso

```python
import asyncio
from chain import configurar_logs, process_text

configurar_logs()
resultado = asyncio.run(process_text("Nuestra API en FastAPI usa Redis..."))
print(resultado.model_dump_json(indent=2))
```

## Pruebas

```bash
python test_reintentos.py                      # offline: verifica reintentos y finish_reason
python test_pipeline.py                        # API real: 3 ejemplos
python test_pipeline.py --truncado             # además fuerza max_tokens=20 para ver el corte
LLM_PROVIDER=anthropic python test_pipeline.py # mismo test con Anthropic
python chain.py                                # un solo ejemplo
```

Las dos pruebas terminan con `PASS: ...` y código de salida `0` si todo funcionó, o con `FAIL: ...` y código `1` si algo falló.

`test_reintentos.py` cubre cuatro escenarios:
1. Respuesta truncada (`finish_reason=length`) y después una válida → 2 llamadas, OK.
2. JSON que no cumple el esquema (lista de tecnologías vacía) y después uno válido → 2 llamadas, OK.
3. Siempre truncado → 3 llamadas y `SalidaIncompletaError`.
4. Sin salida estructurada → 3 llamadas y `SalidaInvalidaError`.

## Ejemplo de salida

Entrada:

> Nuestra API en FastAPI usa Redis como caché y PostgreSQL para persistencia. Desde ayer, con más de 500 usuarios concurrentes, el pool de conexiones a Postgres se agota y las requests devuelven 503.

Salida (ilustrativa; el texto exacto del resumen varía en cada ejecución):

```json
{
  "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "API con caché en Redis y persistencia en PostgreSQL; cuello de botella en conexiones concurrentes que agota el pool y produce errores 503."
}
```

Logs de una ejecución con un reintento (ilustrativos):

```
16:01:19 | INFO    | pipeline | Procesando texto (212 caracteres)
16:01:19 | INFO    | pipeline | Llamando al LLM...
16:01:20 | INFO    | pipeline | Respuesta recibida | finish_reason=length | output_tokens=20
16:01:20 | WARNING | pipeline | Salida INCOMPLETA (finish_reason=length) -> reintento si quedan intentos
16:01:21 | INFO    | pipeline | Llamando al LLM...
16:01:23 | INFO    | pipeline | Respuesta recibida | finish_reason=stop | output_tokens=96
16:01:23 | INFO    | pipeline | Validación OK: 3 tecnologías, criticidad=alta
16:01:23 | INFO    | pipeline | Pipeline completado
```
