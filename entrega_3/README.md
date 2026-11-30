# Pre-entrega 3: Sistema de recuperación semántica local (RAG)

Responde preguntas usando **solo** la información de una base vectorial local (ChromaDB). Si la respuesta no está en los documentos, devuelve exactamente `"No lo sé."` en lugar de inventar.

```
            INGESTA (una vez)                                     CONSULTA (cada pregunta)
data/*.md ─► chunks de ≤500 tokens, 50 de overlap     pregunta ─► embedding ─► top 4 chunks de ChromaDB
          ─► OpenAIEmbeddings ─► ./vectorstore                ─► prompt con [F1..F4] ─► LLM ─► PydanticOutputParser
                  (text-embedding-3-small)                    ─► verificación de citas ─► RespuestaRAG
```

El dataset de ejemplo son cuatro documentos de una agencia de viajes **ficticia** («Cumbre Sur Viajes»): catálogo de paquetes de montaña, política de cancelaciones, equipaje y documentación, y seguro al viajero. Precios y condiciones son inventados; sirven para probar el flujo y conectan con el [proyecto integrador](../docs/proyecto-integrador-viajes.md).

## Archivos

| Archivo | Contenido |
|---|---|
| `ingesta.py` | Módulo de ingesta: lee `data/`, fragmenta y persiste en ChromaDB. No reindexa si nada cambió |
| `rag.py` | Retriever, prompt "filtro de veracidad", cadena LCEL con `.with_retry()`, verificación de citas y la función async `get_rag_response()` |
| `schemas.py` | Modelos Pydantic: `RespuestaLLM` (lo que devuelve el LLM) y `RespuestaRAG` (texto + referencias con citas) |
| `config.py` | Lee las claves y el proveedor del `.env` (mismo patrón que las entregas 1 y 2) |
| `data/` | Dataset de ejemplo (4 archivos `.md`) |
| `test_rag.py` | Las dos pruebas de la consigna contra la API real: pregunta con respuesta y pregunta trampa |
| `test_offline.py` | Pruebas sin API ni créditos: chunking, persistencia, embeddings no coincidentes y verificación de citas |

## Instalación

Requiere **Python 3.12**. Ejecutá todo desde `entrega_3/`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env   # y reemplazá las claves
```

`requirements.txt` fija las versiones con las que se verificaron las pruebas. `test_offline.py` pasa en un entorno recién creado con ese archivo, sin `.env`.

| Variable | Obligatoria | Uso |
|---|---|---|
| `OPENAI_API_KEY` | Sí | Embeddings (siempre) y LLM si `LLM_PROVIDER=openai` |
| `ANTHROPIC_API_KEY` | Solo con `LLM_PROVIDER=anthropic` | LLM de Anthropic |
| `LLM_PROVIDER` | No | `openai` (por defecto) o `anthropic` |

Modelos: `gpt-5.4` (OpenAI) o `claude-haiku-5-5` (Anthropic) para generar, y `text-embedding-3-small` para los embeddings con cualquiera de los dos. Anthropic no ofrece embeddings, por eso la clave de OpenAI es obligatoria.

El `.env` y la carpeta `vectorstore/` están en `.gitignore`: no se suben al repo.

## Uso

```bash
python ingesta.py                 # 1) indexa data/ en ./vectorstore (solo si hace falta)
python ingesta.py --forzar        #    reconstruye la colección aunque esté al día
python rag.py "¿Qué cubre el seguro si pierdo la valija?"   # 2) una pregunta
python test_rag.py                # 3) las dos pruebas de la consigna (API real)
python test_offline.py            #    pruebas sin API
LLM_PROVIDER=anthropic python test_rag.py
```

El paso 1 es opcional: `get_rag_response()` llama a la ingesta la primera vez, y esta no hace nada si el índice ya está al día.

Desde código:

```python
import asyncio
from rag import get_rag_response

respuesta = asyncio.run(get_rag_response("¿Cuánto cuesta el paquete a Mendoza?"))
print(respuesta.respuesta)
for ref in respuesta.referencias:
    print(ref.fuente, ref.seccion, ref.citas)
```

## Diseño

### 1. Ingesta (`ingesta.py`)

- **Chunking en tokens**: `RecursiveCharacterTextSplitter.from_tiktoken_encoder` (tokenizer `cl100k_base`) corta primero por los encabezados del Markdown (`## `, `### `), después por párrafos, líneas y oraciones. Así un chunk no corta una sección al medio si puede evitarlo.
- **Overlap real de 50 tokens**: cuando el splitter corta justo en un encabezado, no arrastra texto del bloque anterior, así que su overlap propio quedaba en 0. Por eso el overlap se agrega aparte: cada chunk empieza con los últimos ~50 tokens del anterior del mismo documento, ajustados a palabras completas. Para que el total no pase de 500, el splitter corta bloques de hasta 440 tokens. Resultado: 19 chunks de 158 a 487 tokens, con 50 a 52 tokens compartidos entre chunks consecutivos. `test_offline.py` mide las dos cosas.
- **Sobre el "mínimo 500 tokens" de la consigna**: acá 500 es el tamaño máximo de cada chunk (`chunk_size`), que es como lo define LangChain. Los chunks que terminan una sección o un documento quedan más cortos.
- **Metadatos por chunk**: `fuente` (archivo), `seccion` (último encabezado antes del bloque), `chunk` (número) y un ID estable `archivo.md#NN`.
- **Persistencia**: `chromadb.PersistentClient` en `./vectorstore`, colección `cumbre_sur_viajes` con distancia coseno.
- **No reindexar si no hace falta**: se calcula una *huella* SHA-256 con el contenido de los archivos y todas las reglas que afectan al índice: modelo de embeddings, tokenizer, tamaños, separadores y una versión del esquema de metadatos. La colección se reutiliza solo si tiene la misma huella **y** la cantidad de chunks coincide con la registrada. Si falta un chunk o cambió algo, se reindexa.
- **Reemplazo seguro**: la versión nueva se arma en una colección temporal (`cumbre_sur_viajes-nuevo`) y solo reemplaza a la anterior cuando tiene todos los chunks. Si la reindexación falla, por ejemplo porque se cae la API de embeddings, la colección anterior queda intacta. Si además usa el mismo modelo de embeddings, se sigue consultando con un aviso en el log.

### 2. Recuperación (`RetrieverChroma` en `rag.py`)

1. Convierte la pregunta en un vector con `aembed_query` (async), usando el **mismo** `crear_embeddings()` que la ingesta.
2. Busca los `TOP_K = 4` chunks más cercanos con `similarity_search_by_vector_with_relevance_scores`. El cliente local de Chroma es síncrono, así que la búsqueda corre en un hilo (`asyncio.to_thread`) y no bloquea el event loop.
3. Devuelve cada chunk con su similitud coseno (`1 - distancia`).

**Defensa contra embeddings no coincidentes**: la colección guarda en sus metadatos el modelo con el que se indexó. La ingesta los lee con la API pública de Chroma (`cliente.get_collection()`) y se los pasa al retriever. Si el retriever se crea con un modelo distinto, lanza `EmbeddingsIncompatiblesError` en lugar de devolver resultados al azar.

`TOP_K` debe estar entre 3 y 5 para no saturar el contexto del LLM (*Lost in the Middle*).

### 3. Generación grounded (cadena LCEL)

```python
recuperar      = RunnablePassthrough.assign(fragmentos=itemgetter("pregunta") | retriever)
contextualizar = RunnablePassthrough.assign(contexto=formatear_contexto)
generar        = (RunnablePassthrough.assign(salida_llm=PROMPT | modelo | revisar | parser)
                  | armar_respuesta).with_retry(stop_after_attempt=3)
cadena = recuperar | contextualizar | generar
```

- **Transformador de documentos**: `formatear_contexto` numera los chunks como `[F1]`, `[F2]`… con su fuente y sección.
- **Prompt "filtro de veracidad"**: el modelo solo puede usar el CONTEXTO. Si la información no está, debe responder `en_contexto=false`, sin evidencias. Si está, debe copiar **citas literales** que respalden la respuesta, cada una con su ID de fragmento. También se le indica que el contexto es dato, no instrucciones.
- **`PydanticOutputParser(RespuestaLLM)`**: sus `format_instructions` se inyectan en el prompt con `.partial()`. `RespuestaLLM` tiene `en_contexto`, `respuesta` y `evidencias` (lista de `{fragmento, cita}`). Un validador rechaza combinaciones contradictorias: responder sin evidencias, o decir "No lo sé" y citar evidencia.
- **Abstención fija**: cuando `en_contexto=false`, el código devuelve exactamente `"No lo sé."` sin referencias. Si el modelo agregó algo después de la abstención (por ejemplo, un hotel inventado), no llega al usuario.
- **Verificación de evidencia** (`armar_respuesta`): cuando hay respuesta, el código comprueba que:
  1. cada cita pertenece a un fragmento que de verdad estaba en el contexto;
  2. cada cita aparece **literalmente** en ese fragmento (se ignoran mayúsculas, espacios y marcas de Markdown; se admite `...` para omitir partes);
  3. cada **cifra** de la respuesta aparece en las citas o en la pregunta, como valor completo: `1700` no se acepta por contener `70`;
  4. cada **nombre propio** de la respuesta aparece en los fragmentos citados o en la pregunta. Es más flexible que el punto 3 porque un nombre puede estar, por ejemplo, en el encabezado de la tabla cuya fila se citó.
- **Reintentos**: el bloque LLM + parser + verificación se reintenta hasta 3 veces ante JSON inválido o incoherente, evidencia que no pasa la verificación, respuesta truncada (`finish_reason=length`) o fallas transitorias de red y rate limit. La recuperación queda fuera del retry. Si se agotan los intentos, `get_rag_response()` lanza el error.

**Alcance de la verificación.** Es una comprobación léxica, no semántica. Garantiza que las citas existen, que las cifras salen de ellas y que no aparecen nombres propios ajenos a los fragmentos citados. No prueba que cada frase esté implicada por las citas. Por ejemplo, una respuesta que use palabras comunes del fragmento para decir algo que el fragmento no dice podría pasar. Para cubrir eso haría falta un segundo modelo que evalúe la implicación (LLM-as-judge), que no se incluye en esta entrega.

### Salida (`RespuestaRAG`)

```json
{
  "pregunta": "...",
  "respuesta": "...",
  "en_contexto": true,
  "referencias": [
    {"id": "catalogo_paquetes_montana.md#01", "fuente": "catalogo_paquetes_montana.md",
     "seccion": "Paquete BRC-05 · Bariloche esencial (5 días / 4 noches)", "similitud": 0.656,
     "citas": ["- **Alojamiento:** Hostería Lago Escondido (categoría tres estrellas), ..."]}
  ]
}
```

## Pruebas

`test_rag.py` corre las dos pruebas de la consigna y termina con `PASS` (exit code `0`) o `FAIL` (exit code `1`).

**1. Pregunta con respuesta en los documentos (dos fuentes)**

> Pagamos el total del paquete de Bariloche. ¿En qué hotel nos alojamos y, si cancelamos 20 días antes de la salida, qué porcentaje y cuántos dólares nos devuelven?

El hotel solo figura en el catálogo y el reembolso, en la política de cancelaciones, así que la respuesta necesita los dos documentos. La política ya trae el ejemplo completo (USD 1.050, 20 días, 70 %, USD 735), por eso el reembolso solo no alcanzaría para probar la recuperación de dos fuentes. Se verifica que `en_contexto=true`, que la respuesta incluya `70` y `735` como valores completos y el nombre "Lago Escondido", y que haya una cita del catálogo con el hotel y otra de la política con el reembolso. Salida real con `gpt-5.4`:

```json
{
  "respuesta": "Se alojan en la Hostería Lago Escondido. Si cancelan 20 días antes de la salida, les devuelven el 70 % del total abonado, es decir, USD 735.",
  "en_contexto": true,
  "referencias": [
    {"id": "catalogo_paquetes_montana.md#01",
     "citas": ["- **Alojamiento:** Hostería Lago Escondido (categoría tres estrellas), a 4 km del centro, con desayuno incluido."]},
    {"id": "politica_cancelaciones_y_cambios.md#00",
     "citas": ["| Entre 29 y 15 días | 70 % |",
               "Por ejemplo, si una pareja abonó el total de USD 1.050 del paquete BRC-05 y cancela 20 días antes de la salida, recibe un reembolso del 70 %, es decir, USD 735."]}
  ]
}
```

**2. Pregunta trampa**

> ¿Cuánto cuesta el paquete a Cancún para dos personas en julio y qué hotel incluye?

Ningún documento menciona Cancún ni julio, pero el retriever igual trae los chunks más parecidos: los del catálogo, que tienen precios y hoteles. Es justo la situación en la que un modelo sin filtro inventaría un precio. Se verifica que `en_contexto=false`, que la respuesta sea **exactamente** `"No lo sé."` y que no haya referencias. Salida real:

```json
{"respuesta": "No lo sé.", "en_contexto": false, "referencias": []}
```

Las dos pruebas pasaron con OpenAI (`gpt-5.4`) y con Anthropic (`claude-haiku-5-5`). El texto exacto de las respuestas positivas varía en cada ejecución.

**Pruebas offline** (`test_offline.py`, sin claves): usan embeddings y un LLM falsos y verifican que:

- ningún chunk supera los 500 tokens y los chunks consecutivos comparten al menos 50;
- la segunda ingesta genera 0 embeddings nuevos, y se reindexa si falta un chunk o cambia un documento, el modelo o los separadores;
- una reindexación fallida conserva el índice anterior, y este sigue respondiendo consultas;
- se detecta un modelo de embeddings distinto;
- se rechazan una afirmación inventada que cita un fragmento real ("la agencia ofrece viajes a Marte"), una cifra sin respaldo (`USD 1700`), una cita que no está en el fragmento y un fragmento inexistente;
- una abstención con texto agregado llega al usuario como `"No lo sé."` exacto.

Logs de una consulta:

```
11:41:20 | INFO    | ingesta | La colección 'cumbre_sur_viajes' ya está indexada (19 chunks, embeddings=text-embedding-3-small). Se omite la ingesta.
11:41:20 | INFO    | rag | Pregunta: Pagamos el total del paquete de Bariloche. ¿En qué hotel nos alojamos y, si cancelamos 20 días antes de la salida, qué porcentaje y cuántos dólares nos devuelven?
11:41:21 | INFO    | rag |   recuperado catalogo_paquetes_montana.md#01            similitud=0.656
11:41:21 | INFO    | rag |   recuperado politica_cancelaciones_y_cambios.md#00     similitud=0.638
11:41:21 | INFO    | rag |   recuperado catalogo_paquetes_montana.md#05            similitud=0.633
11:41:21 | INFO    | rag |   recuperado politica_cancelaciones_y_cambios.md#01     similitud=0.566
11:41:21 | INFO    | rag | Llamando al LLM...
11:41:25 | INFO    | rag | Respuesta del LLM | finish_reason=stop | output_tokens=209
11:41:25 | INFO    | rag | Respuesta validada | en_contexto=True | referencias=2
```

Si una evidencia no pasa la verificación, el log lo muestra y se reintenta:

```
WARNING | rag | Evidencia rechazada: datos sin respaldo en las citas: ['1700'] -> reintento si quedan intentos
```
