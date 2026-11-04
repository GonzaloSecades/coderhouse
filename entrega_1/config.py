# Traemos "Path", una herramienta de Python para trabajar con rutas de archivos.
# La usamos para encontrar el archivo ".env" sin importar desde dónde iniciemos el programa.
from pathlib import Path

# Traemos "SecretStr", un tipo de texto especial pensado para guardar secretos.
# Si imprimimos la clave, se ven asteriscos y no la clave real.
from pydantic import SecretStr

# "BaseSettings" es un molde que llena sus datos leyendo la configuración del programa.
# "SettingsConfigDict" nos deja explicarle a ese molde dónde y cómo debe leerla.
from pydantic_settings import BaseSettings, SettingsConfigDict

# Traemos "LLMProvider" para aceptar solo proveedores que la aplicación sabe usar.
from schemas import LLMProvider


# Creamos el molde "Settings": es la lista de configuración que necesita la aplicación.
# Al heredar de "BaseSettings", busca sus valores en variables de entorno y en ".env".
class Settings(BaseSettings):
    # "model_config" guarda las instrucciones de lectura de este molde.
    # "env_file" apunta al ".env" que está junto a este archivo, porque "__file__" es este archivo
    # y ".parent" es su carpeta.
    # "extra='ignore'" ignora otras claves del ".env", como "PINECONE_API_KEY", en vez de dar error.
    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent / ".env", extra="ignore"
    )

    # Esta es la clave de OpenAI; Pydantic la busca como "OPENAI_API_KEY" en el ".env".
    # No tiene valor por defecto, así que el programa avisa con un error si falta.
    openai_api_key: SecretStr
    # Esta es la clave de Anthropic; Pydantic la busca como "ANTHROPIC_API_KEY" en el ".env".
    # También es obligatoria, porque sin ella no podemos conectarnos a esa API.
    anthropic_api_key: SecretStr
    # Este es el proveedor por defecto; Pydantic lo busca como "LLM_PROVIDER" en el ".env".
    # Si no está definido, usamos "openai", y un valor desconocido da error al iniciar.
    llm_provider: LLMProvider = "openai"


# Creamos una sola copia de la configuración, y aquí es cuando se lee y se revisa el ".env".
# Los demás archivos pueden importar "settings" y usar siempre los mismos valores.
# El "pyright: ignore" evita una falsa alarma de VS Code: cree que faltan las claves como
# argumentos, pero "BaseSettings" las lee del ".env" cuando el programa se ejecuta.
settings = Settings()  # pyright: ignore[reportCallIssue]

# Decisión: creamos este archivo para tener toda la configuración en un solo lugar, separar las
# claves secretas del código y detectar al iniciar si falta alguna, antes de llamar a una API.
