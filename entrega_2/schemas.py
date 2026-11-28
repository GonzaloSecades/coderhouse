# Este archivo define el "contrato" del pipeline: la forma exacta que debe tener la salida.
# Si el LLM devuelve algo que no cumple estas reglas, Pydantic lanza un error de validación
# y la cadena puede reintentar.

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Proveedores que sabemos usar (igual que en la Entrega 1).
LLMProvider = Literal["openai", "anthropic"]


# "str, Enum" hace que cada valor sea a la vez un texto y una opción cerrada.
# Así el JSON final muestra "alta" y no "NivelCriticidad.ALTA".
class NivelCriticidad(str, Enum):
    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


class ExtraccionTecnica(BaseModel):
    """Entidades técnicas extraídas de un texto (descripción de arquitectura, log, etc.)."""

    # "extra='forbid'" rechaza campos que no pedimos; "str_strip_whitespace" limpia espacios.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    # Las descripciones de cada campo viajan dentro del JSON Schema que recibe el LLM,
    # así que también funcionan como instrucciones para el modelo.
    tecnologias: list[str] = Field(
        min_length=1,
        description=(
            "Tecnologías, lenguajes, frameworks, bases de datos, servicios o herramientas "
            "mencionadas explícitamente en el texto, con su nombre oficial "
            "(ej. 'PostgreSQL', no 'postgres'). Sin duplicados."
        ),
    )
    nivel_de_criticidad: NivelCriticidad = Field(
        description=(
            "Gravedad técnica de la situación descrita: 'alta' si hay caída, pérdida de "
            "datos, fallo de seguridad o impacto en producción; 'media' si hay degradación "
            "o riesgo; 'baja' si es informativo o sin impacto."
        ),
    )
    resumen_tecnico: str = Field(
        min_length=20,
        max_length=400,
        description="Resumen técnico de una o dos oraciones, en español.",
    )

    # Este validador corre DESPUÉS de que Pydantic confirma que es una lista de strings.
    # Quita entradas vacías y duplicados (sin importar mayúsculas), respetando el orden.
    @field_validator("tecnologias")
    @classmethod
    def limpiar_tecnologias(cls, valores: list[str]) -> list[str]:
        vistas: set[str] = set()
        limpias: list[str] = []
        for valor in valores:
            valor = valor.strip()
            if valor and valor.lower() not in vistas:
                vistas.add(valor.lower())
                limpias.append(valor)
        # Si después de limpiar no queda nada, la salida no sirve: forzamos el error.
        if not limpias:
            raise ValueError("la lista de tecnologías no puede quedar vacía")
        return limpias
