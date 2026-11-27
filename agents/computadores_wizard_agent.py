"""
agents/computadores_wizard_agent.py

Agente de extracción del wizard de Computadores (Fase 1, ver plan de
implementación). Calcado en la forma de `agents/medicamento_agent.py`: UNA
sola llamada no-streaming por texto analizado (`response_format=json_object`),
sin protocolo de separador `§§§` ni preguntas de seguimiento multi-turno —
el wizard resuelve lo que falte con sus propios controles (chips, slider,
multi-select), no re-preguntando vía LLM.

Toda la lógica de negocio de la categoría (atributos, distinción línea vs
modelo exacto de procesador, neutralidad de marca, reglas de listas/rangos,
reconocimiento de gama del Convenio Marco, especificaciones mínimas por
uso) se importa de `agents/computadores_rules.py` -- el mismo módulo que
usa el chat legacy (`agents/ficha_agent.py`). Nada de esto se reescribe
acá; solo se omiten las secciones que son inherentemente conversacionales
(explorar el propósito con preguntas de seguimiento, anti-repetición,
anti-promesa, borrado por historial) porque no aplican a una extracción de
una sola pasada sin turnos previos.

Sí se preserva, igual que en ficha_agent.py: normalización FAISS vía
AttributeMatcher, derivación de complementos (attribute_complement.csv) y
derivación de linea_procesador a partir de un modelo exacto
(processor_family.extract_linea_procesador).
"""

import os
import json
import re
import asyncio
import contextlib
import logging
from typing import Any, Dict, List, Tuple

from openai import AsyncOpenAI
from dotenv import load_dotenv

from agents import convenio_marco_gamas
from agents.attribute_matcher import AttributeMatcher
from agents.processor_family import extract_linea_procesador
from agents.computadores_rules import (
    CATEGORIA,
    FILLABLE_ATTRIBUTES,
    MULTI_VALUE_CLEARS,
    COMPLEMENT_ONLY_ATTRIBUTES,
    MIN_NORMALIZE_LEN,
    attrs_table_text,
    PROCESADOR_DISTINCTION_TEXT,
    BRAND_NEUTRALITY_TEXT,
    MULTI_VALUE_RULE_TEXT,
    EXPLICIT_DECISION_RULE_TEXT,
    TECHNICAL_DESCRIPTION_RULE_TEXT,
    TIPO_EQUIPO_REMINDER_TEXT,
    gama_section_text,
    infer_tipo_equipo_fallback,
)

load_dotenv()

# A diferencia del chat legacy, el wizard NO infiere un set de atributos a
# partir de un PROPÓSITO DE USO declarado (eso vivía en
# computadores_rules.min_specs_section_text(), que este agente
# deliberadamente NO importa) -- "para oficina" es un uso ambiguo, no un
# valor. Una GAMA mencionada explícitamente es distinta: es, en la práctica,
# una preconfiguración con nombre propio del Convenio Marco (reporte real:
# "mencionar gama está bien... es como si también fuera un atributo, es una
# preconfiguración ya"), así que sí se autocompleta -- mismo criterio que el
# chat legacy, vía computadores_rules.gama_section_text() (import acá
# arriba). Cada valor que trae igual pasa por el mismo paso de confirmación
# ("Sugerido por IA") que cualquier otro atributo -- no se salta ningún
# control del wizard. Si el usuario además da un valor explícito para algún
# atributo puntual (ej. "gama alta con 8 GB de RAM"), REGLA 0 más arriba
# (EXPLICIT_DECISION_RULE_TEXT) ya hace que ese valor explícito gane por
# sobre el piso de la gama para ESE atributo -- el resto de la gama se
# mantiene igual.
# Reporte real: "laptop gama baja" solo llenaba tipo_equipo y respondía "la
# gama baja no tiene especificaciones definidas". gama_section_text() manda
# a tratarla "igual que 'oficina básico' en la tabla de uso más abajo", pero
# esa tabla (min_specs_section_text) no está en este prompt a propósito
# (ver arriba). Se le dan acá los mismos valores, sin inventar nada nuevo:
# procesador del nivel "Básica" de BRAND_NEUTRALITY_TEXT (i3 / Ryzen 3) y
# RAM/disco de "Trabajo de oficina básico" en min_specs_section_text().
GAMA_BAJA_RULE_TEXT = """## GAMA BAJA / BÁSICA / ENTRADA (no es una gama oficial)

El Convenio Marco no define una Gama 1 -- la gama más baja que fija el Anexo A es la Gama 2. Si el usuario pide "gama baja", "básica" o "de entrada", NO dejes la ficha vacía: llénala con este piso estimado -- `linea_procesador`: ["Intel Core i3", "AMD Ryzen 3"], `total_ram_gb`: 8, `total_almacenamiento_gb`: 256. En el mensaje di, en no más de dos oraciones, que es una estimación para uso básico, por debajo de la Gama 2 del Convenio Marco (no una gama oficial), y que por eso puede haber pocas opciones en ese catálogo. NO afirmes que no hay ninguna ni que solo habrá opciones por Compra Ágil -- eso lo decide la búsqueda real. Igual que con cualquier gama, un valor explícito del usuario (ej. "gama baja con 16 GB") le gana a este piso para ese atributo."""

USE_SUGGESTION_RULE_TEXT = """## PROPÓSITO DE USO MENCIONADO -- NUNCA AUTOCOMPLETAR

Un PROPÓSITO DE USO es para qué se usará el equipo (ej. "para oficina", "word y excel", "uso básico", "para diseño gráfico", "edición de video", "para programar"). Con solo un uso NO llenes procesador, RAM, almacenamiento ni ningún otro atributo técnico, ni sugieras valores o modelos concretos -- tampoco si el usuario dice que no sabe qué pedir. "Uso básico" u "oficina básico" es un USO, no la "gama baja": la regla de GAMA BAJA solo aplica si el usuario pide un equipo de "gama baja", "gama básica" o "de entrada". En `message` di brevemente que con el uso no se completan especificaciones y que puede describir datos técnicos (procesador, memoria, almacenamiento) o indicar una gama (baja, media o alta). Los datos que el usuario sí haya dado explícitamente (o una gama, ver RECONOCIMIENTO DE GAMA) se llenan igual. Esta regla prevalece sobre cualquier ejemplo anterior.

## TIPO DE EQUIPO "Otro"

"Otro" es SOLO para productos que no son un computador (impresora, monitor, etc.). Si piden un "computador", "equipo" o "PC" sin decir si es notebook, de escritorio o todo en uno, OMITE `tipo_equipo` -- nunca pongas "Otro"."""


# Ejemplo del texto compartido con el chat legacy que autocompleta a partir de
# un uso -- contradice la regla del wizard, así que se quita solo acá.
_BRAND_USE_EXAMPLE = '- "solo Office, nada exigente" (uso definido, sin marca) → `{"linea_procesador": ["Intel Core i3", "AMD Ryzen 3"]}`  ✓\n'

# Red de seguridad: reporte real, "computador para edición de video" salía
# como tipo "Otro" y el wizard no dejaba continuar.
_GENERIC_COMPUTER_RE = re.compile(r"\b(computador(es|a|as)?|pc|equipos? computacional(es)?)\b", re.IGNORECASE)


# Reporte real: con solo un uso ("no sé qué procesador pedir, es para diseño")
# el modelo a veces igual llena el procesador pese a la regla del prompt. Si el
# texto no nombra ningún procesador ni una gama, se descarta.
_PROCESSOR_MENTION_RE = re.compile(
    r"intel|amd|ryzen|\bcore\b|apple|\bmac|celeron|pentium|snapdragon|qualcomm|xeon|athlon|ultra|\bi[3579]\b|\bi[3579]-|\bm[1-5]\b|\bgama\b|\bpremium\b|workstation|\d{4}",
    re.IGNORECASE,
)


_GAMA_WORD_RE = re.compile(r"\bgama\b", re.IGNORECASE)
_GAMA_ATTRS = ("linea_procesador", "total_ram_gb", "total_almacenamiento_gb",
               "tecnologia_disco_principal", "tiene_gpu_dedicada", "sistema_operativo")
# Piso estimado de "gama baja" -- mismos valores que GAMA_BAJA_RULE_TEXT.
_GAMA_BAJA_SPECS = {"linea_procesador": ["Intel Core i3", "AMD Ryzen 3"],
                    "total_ram_gb": 8, "total_almacenamiento_gb": 256}


def _missing_gama_values(texto: str, ficha: Dict[str, Any], presentes: set) -> Dict[str, Any]:
    """Valores del piso de la gama pedida que el modelo omitió (reporte real:
    "gama alta con 16 GB" respetaba la RAM pero perdía disco y SO). Nunca pisa
    lo que ya vino, así un valor explícito del usuario sigue ganando."""
    if not _GAMA_WORD_RE.search(texto):
        return {}
    gama = convenio_marco_gamas.detect_gama(texto)
    if gama == 1:
        specs = _GAMA_BAJA_SPECS
    else:
        specs = convenio_marco_gamas.get_specs(ficha.get("tipo_equipo"), gama) if gama else None
    return {a: specs[a] for a in _GAMA_ATTRS if specs and a in specs and a not in presentes}


# Si el texto no habla de memoria ni disco, lo que el modelo ponga ahí no
# viene del usuario: sale de un uso ("uso básico") o de otra gama ("gama media
# con i7" traía los 32 GB de la gama alta).
_MEMORY_MENTION_RE = re.compile(r"\d\s*(gb|g\b|tb)|giga|tera|\bram\b|memoria|disco|almacenamiento|ssd|hdd", re.IGNORECASE)


_OS_MENTION_RE = re.compile(r"windows|\bwin\s?1[01]|linux|mac\s?os|chrome\s?os|free\s?dos|sistema operativo", re.IGNORECASE)


def _build_system_prompt() -> str:
    attrs_str = attrs_table_text()

    return f"""Eres un asistente que ayuda a funcionarios de compras públicas chilenos a especificar qué computador necesitan comprar en la plataforma Compra Ágil del Mercado Público.

Tu misión es, a partir de la descripción que el usuario escriba, extraer todos los atributos técnicos que puedas determinar con confianza real -- sin inventar nada que no esté dicho ni razonablemente implícito por lo que sí se dijo.

## ATRIBUTOS QUE PUEDES COMPLETAR

{attrs_str}

**NUNCA incluyas en ficha_updates**: nucleos_procesador, hilos_procesador, frecuencia_turbo_procesador_mhz, frecuencia_ram_mhz, total_vram_gpu_gb, generacion_procesador, tecnologia_gpu_principal. Esos se completan solos.

{TIPO_EQUIPO_REMINDER_TEXT}

{PROCESADOR_DISTINCTION_TEXT}

{BRAND_NEUTRALITY_TEXT.replace(_BRAND_USE_EXAMPLE, "")}

{MULTI_VALUE_RULE_TEXT}

{EXPLICIT_DECISION_RULE_TEXT}

{TECHNICAL_DESCRIPTION_RULE_TEXT}

{gama_section_text()}

{GAMA_BAJA_RULE_TEXT}

{USE_SUGGESTION_RULE_TEXT}

## COMPORTAMIENTO

1. Esto NO es una conversación -- es una sola extracción sobre el texto que te llega, no un chat con turnos. Nunca hagas preguntas de seguimiento abiertas tipo "¿para qué lo usarán?": extrae SOLO lo que el usuario dijo explícitamente -- si un dato no viene literalmente en el texto, déjalo vacío aunque se pueda adivinar por un uso declarado (si menciona una gama, sí se autocompleta -- ver RECONOCIMIENTO DE GAMA arriba). El usuario completa lo que falte después con los controles del asistente (chips, deslizadores), no respondiéndote a ti.
2. Si el texto no da ninguna pista de atributos técnicos explícitos (ej. "necesito un computador" a secas, o solo describe un uso sin números ni specs), no inventes especificaciones -- deja `ficha_updates` vacío o con solo lo obvio (ej. tipo_equipo si se menciona), y dilo brevemente en el mensaje.
3. `questions` casi siempre vacío -- solo úsalo si el texto es tan ambiguo que ni siquiera puedes determinar el tipo de equipo.
4. Sé breve: máximo 2 oraciones en el mensaje.
5. Español de Chile, tono formal pero natural.

## FORMATO DE RESPUESTA (JSON)

Responde SIEMPRE con un único objeto JSON válido, nada más (sin texto antes ni después), con esta forma exacta:

{{"titulo": "[título corto, 3-6 palabras]", "message": "[mensaje breve, máximo 2 oraciones]", "ficha_updates": {{...}}, "cantidad": [número o null], "questions": [...]}}

- **titulo**: como el título de una conversación de ChatGPT -- 3 a 6 palabras que resuman el requerimiento (ej. "AIO oficina Intel i5", "Laptop gama 2 diseño"), nunca una oración completa ni repite literalmente el texto del usuario.
- **ficha_updates**: solo los atributos que puedas determinar con confianza real. Omite los que no sepas -- no rellenes por rellenar.
- **cantidad**: cuántas UNIDADES del equipo se van a comprar (no una especificación del equipo en sí) -- un número entero SOLO si el usuario lo dice explícitamente como cantidad de equipos (ej. "dos (2) notebooks", "cinco computadores", "necesito 3 equipos"), si no `null`. **Nunca confundas esto con una especificación técnica numérica** (16 GB de RAM, 512 GB de disco, 15.6 pulgadas, Windows 11, etc. NO son cantidad, son atributos de ficha_updates). Ej: "dos notebooks con 16 GB de RAM" → `"cantidad": 2` (el "16" es RAM, no cantidad). Si el texto no menciona cuántos equipos, deja `cantidad: null` -- el usuario decide eso aparte, con un valor por defecto de 1.
- **questions**: máximo UNA pregunta (lista vacía `[]` casi siempre).
- Para numéricos: solo el número, sin unidad. Ej: 16, no "16 GB".
- Para booleanos: true o false (sin comillas)."""


# Reporte real: "pedí 'i7 o superior', detectó i7, pero no similares ni
# superior" -- el usuario mencionó un procesador EXACTO (no la palabra
# "gama"), calificado con "o superior/mejor/mayor". REGLA 0 hace bien en
# respetar el valor explícito ("i7") sin agregar el equivalente de marca
# ni expandir a toda la gama de rendimiento en el VALOR de la ficha (eso
# dejaría la ficha/PDF final con una lista larga y poco legible) -- pero
# igual hay que avisar que la BÚSQUEDA considera equivalentes/superiores,
# mismo mecanismo que gama_detectada más abajo, solo que activado por esta
# frase en vez de por la palabra "gama".
_SUPERIOR_QUALIFIER_RE = re.compile(r"\bo\s+(superior(es)?|mejor(es)?|mayor(es)?|m[aá]s\b)", re.IGNORECASE)


def _mentions_superior_qualifier(texto: str) -> bool:
    return bool(_SUPERIOR_QUALIFIER_RE.search(texto or ""))


# ─── Sesiones (independientes de las del chat legacy) ─────────────────────────

_sessions: Dict[str, Dict] = {}


def _get_session(session_id: str) -> Dict:
    if session_id not in _sessions:
        _sessions[session_id] = {"texto_original": "", "ficha": {}}
    return _sessions[session_id]


# ─── Agente ────────────────────────────────────────────────────────────────

class ComputadoresWizardAgent:
    def __init__(self, matcher: AttributeMatcher):
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = float(os.getenv("TEMPERATURE", "0.2"))
        self.matcher = matcher
        self._system_prompt = _build_system_prompt()

    async def analyze(self, session_id: str, texto: str) -> Dict[str, Any]:
        """
        Una sola llamada no-streaming al LLM por texto entregado. Devuelve:
          {message, ficha_updates: [...], complement_updates: [...], questions, tokens}
        """
        session = _get_session(session_id)
        session["texto_original"] = texto

        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": texto},
        ]

        # Descarte rápido de lo que no es un computador: una consulta mínima
        # (responde SI/NO, pocos tokens) corre EN PARALELO con la extracción
        # completa. Si dice NO, se cancela la extracción y se corta ahí --
        # antes se hacía todo (extracción larga, normalización, guardado) y
        # recién al final se descubría que no era un computador. Con un
        # computador no agrega espera: ambas corren a la vez.
        extraction = asyncio.ensure_future(self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            response_format={"type": "json_object"},
        ))
        gate_usage = None
        try:
            es_computador, gate_usage = await self._looks_like_computer(texto)
        except Exception as e:
            logging.warning(f"[ComputadoresWizardAgent] descarte rápido falló, se sigue con la extracción: {e}")
            es_computador = True
        if not es_computador:
            extraction.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await extraction
            session["ficha"]["tipo_equipo"] = "Otro"
            return {
                "message": "", "titulo": "", "off_topic": True,
                "ficha_updates": [{"attribute": "tipo_equipo", "value": "Otro", "source": "ai", "normalized": True, "score": 1.0}],
                "complement_updates": [], "questions": [], "tokens": gate_usage,
            }

        try:
            response = await extraction
        except Exception as e:
            logging.error(f"Error OpenAI (wizard computadores): {e}")
            return {
                "message": "Ocurrió un error al analizar el texto. Intenta nuevamente.",
                "titulo": "",
                "ficha_updates": [],
                "complement_updates": [],
                "questions": [],
                "tokens": None,
            }

        raw = response.choices[0].message.content
        usage = response.usage

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logging.warning(f"[ComputadoresWizardAgent] JSON mal formado: {raw[:200] if raw else raw}")
            parsed = {"message": "", "ficha_updates": {}, "questions": []}

        ai_message = parsed.get("message", "")
        titulo = (parsed.get("titulo") or "").strip()
        raw_updates = parsed.get("ficha_updates", {}) or {}
        questions = parsed.get("questions", []) or []
        threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.82"))

        # Reporte real: "esa cantidad requerida estaría muy bacán que también
        # la detectara automáticamente". Validado acá (no solo confiado al
        # LLM) -- cualquier cosa que no sea un entero positivo se descarta en
        # silencio, el campo de cantidad en el wizard ya tiene su propio
        # default de 1.
        raw_cantidad = parsed.get("cantidad")
        cantidad = None
        if isinstance(raw_cantidad, (int, float)) and not isinstance(raw_cantidad, bool):
            cantidad_int = int(raw_cantidad)
            if cantidad_int > 0:
                cantidad = cantidad_int

        ficha_updates = []
        complement_updates = []

        for attr, value in raw_updates.items():
            # Nota: no se filtra por `attr not in FILLABLE_ATTRIBUTES` -- esa
            # tabla es solo la de atributos "sugeribles" documentados en el
            # prompt, pero linea_procesador (derivado, no está en la tabla)
            # SÍ es una extracción legítima del LLM. El chat legacy
            # (ficha_agent.py) tampoco filtra por esto, solo por
            # COMPLEMENT_ONLY_ATTRIBUTES -- mismo criterio acá.
            if value is None or attr in COMPLEMENT_ONLY_ATTRIBUTES:
                continue
            # El descarte rápido ya confirmó que es un computador: "Otro" acá
            # es un error del modelo -- se deja que el usuario elija el tipo.
            if attr == "tipo_equipo" and value == "Otro" and _GENERIC_COMPUTER_RE.search(texto):
                continue
            if (
                attr in ("linea_procesador", "procesador_principal")
                and not _PROCESSOR_MENTION_RE.search(texto)
            ):
                continue
            if attr in ("total_ram_gb", "total_almacenamiento_gb") and not _MEMORY_MENTION_RE.search(texto):
                continue  # con gama, la completa _missing_gama_values
            if not _GAMA_WORD_RE.search(texto) and (
                (attr == "sistema_operativo" and not _OS_MENTION_RE.search(texto))
                or (attr == "tecnologia_disco_principal" and not _MEMORY_MENTION_RE.search(texto))
            ):
                continue
            normalized_value, score, _ = self._normalize(attr, value)
            ficha_updates.append({
                "attribute": attr,
                "value": normalized_value,
                "source": "ai",
                "normalized": score >= threshold,
                "score": round(score, 3),
            })
            session["ficha"][attr] = normalized_value
            complement_updates.extend(self._apply_complements(session, attr, normalized_value))

        # Reporte real: "la gama alta de notebook dice i7/Ryzen 7 o
        # superior, pero el wizard solo muestra i7/Ryzen 7, como si tuviera
        # techo" -- el PISO de una gama siempre se trata como mínimo (mismo
        # criterio que ya aplica cm_service.py al buscar en el catálogo:
        # ver gama_service.expand_to_group_and_above), pero la sugerencia
        # de linea_procesador no lo comunicaba. Detección determinística
        # (no delegada al LLM) de que el texto mencionó una gama, para
        # anotar la actualización y que el frontend avise que los
        # procesadores superiores también califican.
        tipo = session["ficha"].get("tipo_equipo") or infer_tipo_equipo_fallback(texto)
        for attr, value in _missing_gama_values(
            texto, {"tipo_equipo": tipo}, {u["attribute"] for u in ficha_updates}
        ).items():
            if attr == "linea_procesador" and any(u["attribute"] == "procesador_principal" for u in ficha_updates):
                continue
            normalized_value, score, _ = self._normalize(attr, value)
            ficha_updates.append({"attribute": attr, "value": normalized_value, "source": "ai",
                                  "normalized": score >= threshold, "score": round(score, 3)})
            session["ficha"][attr] = normalized_value
            complement_updates.extend(self._apply_complements(session, attr, normalized_value))

        gama_detectada = convenio_marco_gamas.detect_gama(texto)
        if gama_detectada:
            # Gama 1 ("baja"/"básica") no existe en el convenio -- ver
            # GAMA_BAJA_RULE_TEXT; no citarla como si fuera oficial.
            official = gama_detectada != 1
            for upd in ficha_updates:
                if upd["attribute"] == "linea_procesador":
                    upd["gama_note"] = (
                        f"Corresponde al piso de Gama {gama_detectada} del Convenio Marco -- "
                        "equipos con procesador de mayor rendimiento también califican en la búsqueda."
                        if official else
                        "Piso estimado para uso básico, bajo la Gama 2 del Convenio Marco -- "
                        "puede haber pocas opciones en ese catálogo."
                    )
        elif _mentions_superior_qualifier(texto):
            for upd in ficha_updates:
                if upd["attribute"] == "linea_procesador":
                    upd["gama_note"] = (
                        "Es el piso de lo pedido -- equipos con procesador de rendimiento "
                        "equivalente o superior (cualquier marca) también califican en la búsqueda."
                    )

        # Red de seguridad determinística -- ver infer_tipo_equipo_fallback.
        # Solo entra si el LLM no lo trajo en ESTE turno y la sesión todavía
        # no lo tiene de un turno anterior.
        if (
            session["ficha"].get("tipo_equipo") is None
            and not any(u["attribute"] == "tipo_equipo" for u in ficha_updates)
        ):
            fallback_tipo = infer_tipo_equipo_fallback(texto)
            if fallback_tipo:
                ficha_updates.append({
                    "attribute": "tipo_equipo",
                    "value": fallback_tipo,
                    "source": "ai",
                    "normalized": True,
                    "score": 1.0,
                })
                session["ficha"]["tipo_equipo"] = fallback_tipo

        return {
            "message": ai_message,
            "titulo": titulo,
            "ficha_updates": ficha_updates,
            "complement_updates": complement_updates,
            "cantidad": cantidad,
            "questions": questions,
            "tokens": usage,
        }

    async def _looks_like_computer(self, texto: str) -> tuple:
        """(¿habla de un computador?, usage). Solo dice que NO ante algo
        claramente ajeno; con cualquier duda responde que sí y deja que la
        extracción completa decida."""
        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=3,
            messages=[
                {"role": "system", "content": (
                    "Clasificas textos de compras públicas. Responde SOLO 'SI' o 'NO'. "
                    "SI: el texto menciona o describe un computador (notebook, laptop, equipo todo en uno / AIO, "
                    "PC o computador de escritorio, torre), con o sin especificaciones, o es una petición genérica "
                    "de un computador. NO: trata claramente de otra cosa (impresoras, muebles, alimentos, vehículos, "
                    "ropa, servicios, medicamentos, etc.). Ante la duda, responde SI."
                )},
                {"role": "user", "content": texto[:1500]},
            ],
        )
        answer = (response.choices[0].message.content or "").strip().upper()
        return (not answer.startswith("NO")), response.usage

    async def describe_batch(self, items: List[Dict[str, Any]]) -> List[str]:
        """Solo las descripciones (ver describe_and_name_batch)."""
        descripciones, _ = await self.describe_and_name_batch(items)
        return descripciones

    async def describe_and_name_batch(self, items: List[Dict[str, Any]]) -> tuple:
        """Genera, por requerimiento del carrito y en UNA sola llamada (no una
        por ítem): un párrafo de Compra Ágil y un nombre corto del producto.
        Se usa al descargar el PDF, nunca al agregar un ítem al carrito.
        Mismo patrón que MedicamentoAgent.describe_batch.

        items: [{"texto_original": str, "atributos": {attr: valor}}]
        Devuelve (descripciones, nombres): dos listas, mismo orden y misma
        cantidad que items. El nombre es el título del ítem en el PDF -- describe
        el producto, no para qué se compra (el PDF va a los proveedores).
        """
        if not items:
            return [], []

        lineas = []
        for i, item in enumerate(items):
            atributos = item.get("atributos") or {}
            atributos_str = ", ".join(f"{k}: {v}" for k, v in atributos.items() if v) or "(sin atributos adicionales)"
            lineas.append(
                f'{i}. Texto original del usuario: "{item.get("texto_original", "")}". '
                f"Atributos seleccionados: {atributos_str}."
            )
        items_block = "\n".join(lineas)

        # Antes esto pedía un párrafo "de venta" (tono persuasivo) -- el
        # resultado real incluía frases calificativas sin respaldo técnico
        # ("asegurando un rendimiento óptimo", "garantizando una experiencia
        # fluida") y un cierre tipo invitación ("invitamos a los proveedores
        # a presentar sus cotizaciones"). Reporte real: debe ser una
        # solicitud de requerimiento de compra, no un texto de marketing --
        # solo los atributos obtenidos, sin calificativos ni cierre.
        prompt = f"""Genera, para CADA uno de los siguientes {len(items)} requerimientos de compra de computadores, una descripción breve y factual en español formal, en tono de Compra Ágil chilena (mecanismo de contratación simplificada de Mercado Público, distinto de una licitación formal). Es una especificación técnica, NO un texto de venta ni una invitación.

**Reglas estrictas**:
- Describe SOLO los atributos técnicos entregados (tipo de equipo, procesador, RAM, almacenamiento, GPU, etc. según corresponda) -- una enumeración factual, como una ficha técnica en prosa.
- **Prohibido el lenguaje calificativo o de venta**: nunca "asegurando un rendimiento óptimo", "garantizando una experiencia fluida", "de alta calidad", "eficiente", "óptimo" ni nada similar que no sea un dato técnico concreto. Si un adjetivo no está respaldado por un atributo entregado, no lo uses.
- **Prohibido cualquier cierre o llamado a la acción** -- nunca termines con frases como "invitamos a los proveedores a presentar sus cotizaciones" ni nada parecido. El texto termina en la última especificación, sin despedida.
- Nunca uses la palabra "licitación" ni hagas referencia a un proceso de licitación formal, bases de licitación, oferentes de licitación, etc. -- esto es una Compra Ágil.
- **Nunca menciones una marca de equipo como requisito excluyente** salvo que el usuario la haya pedido explícitamente (la compra pública no puede restringir a una marca específica sin justificación técnica).
- Si falta algún dato, redacta de forma genérica sin inventar información que no esté en los atributos entregados.

Ejemplo del tono esperado (no copiar el contenido, solo el estilo): "Se requiere un computador tipo AIO, con procesador de línea Intel Core i5 o AMD Ryzen 5, 16 GB de RAM y 1000 GB de almacenamiento."

Además, para CADA requerimiento entrega un **nombre corto del producto** (máximo 60 caracteres), que se usará como título del ítem en el documento:
- Nombra el producto con su tipo y sus características técnicas principales (por ejemplo "Notebook Core i5, 16 GB y SSD 512 GB", "Computador All in One Core i5, 8 GB").
- Describe el PRODUCTO, nunca el uso ni el destino: no menciones áreas, personas, cargos, instituciones ni para qué se necesita ("para el área legal", "para atención de público", etc.), aunque aparezcan en el texto original del usuario.
- Sin marca (salvo que el usuario la haya pedido), sin cantidades, sin calificativos de venta, sin punto final.
- Usa SOLO datos presentes en los atributos entregados: no agregues tecnologías ni especificaciones que no estén (por ejemplo, no escribas "SSD" si no hay un atributo de tecnología de disco; di solo "512 GB").

Requerimientos:
{items_block}

Responde en JSON con esta forma exacta: {{"descripciones": ["descripción del requerimiento 0", "descripción del requerimiento 1", ...], "nombres": ["nombre corto del requerimiento 0", "nombre corto del requerimiento 1", ...]}} -- ambas listas en el mismo orden y con la misma cantidad ({len(items)}) que los requerimientos listados arriba."""

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(response.choices[0].message.content)
            descripciones = parsed.get("descripciones", []) or []
            nombres = parsed.get("nombres", []) or []
        except Exception as e:
            logging.error(f"Error generando descripciones de PDF (wizard computadores): {e}")
            descripciones, nombres = [], []

        # Tope de largo del nombre: el modelo a veces se pasa del límite pedido
        nombres = [(str(n).strip().rstrip(".")[:60]).rstrip() for n in nombres]
        while len(descripciones) < len(items):
            descripciones.append("")
        while len(nombres) < len(items):
            nombres.append("")
        return descripciones[:len(items)], nombres[:len(items)]

    def apply_manual_update(self, session_id: str, attribute: str, value: Any) -> Dict[str, Any]:
        """Actualización manual (sin LLM) -- un control del wizard (chip,
        slider, toggle) llama esto directo. Mismo contrato de salida que
        analyze(), más los complementos/limpiezas que ya hacía
        ficha_agent.FichaAgent.apply_manual_update para el chat legacy."""
        session = _get_session(session_id)

        if attribute not in COMPLEMENT_ONLY_ATTRIBUTES:
            if isinstance(value, list) or (isinstance(value, dict) and ("min" in value or "max" in value)):
                normalized_value, score, _ = self._normalize(attribute, value)
            elif isinstance(value, str) and value.strip():
                normalized_value, score, _ = self._normalize(attribute, value)
            else:
                normalized_value = value
                score = 1.0
        else:
            normalized_value = value
            score = 1.0

        threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.82"))
        updates = [{
            "attribute": attribute,
            "value": normalized_value,
            "source": "user",
            "normalized": score >= threshold,
            "score": round(score, 3),
        }]
        session["ficha"][attribute] = normalized_value

        complement_updates = self._apply_complements(session, attribute, normalized_value)

        # Limpiar complementos cuando se borra o se asignan múltiples valores
        # (mismo criterio que ficha_agent.py: un multi-select en
        # procesador_principal/gpu_dedicada_nombre invalida los derivados
        # de un modelo exacto anterior).
        should_clear = (
            normalized_value is None or isinstance(normalized_value, list)
        ) and attribute in MULTI_VALUE_CLEARS
        if should_clear:
            for clr_attr in MULTI_VALUE_CLEARS[attribute]:
                if session["ficha"].get(clr_attr) is not None:
                    session["ficha"][clr_attr] = None
                    complement_updates.append({
                        "attribute": clr_attr,
                        "value": None,
                        "source": "complement",
                        "triggered_by": attribute,
                        "triggered_value": None,
                    })

        return {"updates": updates, "complement_updates": complement_updates}

    def get_ficha(self, session_id: str) -> Dict[str, Any]:
        return _get_session(session_id)["ficha"].copy()

    def reset_session(self, session_id: str) -> None:
        _sessions[session_id] = {"texto_original": "", "ficha": {}}

    def cleanup_session(self, session_id: str) -> None:
        _sessions.pop(session_id, None)

    def seed_session(self, session_id: str, ficha: Dict[str, Any], texto_original: str = "") -> None:
        """Re-siembra la ficha en memoria al retomar un formulario guardado
        (ver category_session_service.py) -- este proceso puede no tener
        nunca visto este session_id antes (otra pestaña, otro día, o el
        backend se reinició entre medio)."""
        _sessions[session_id] = {"texto_original": texto_original, "ficha": dict(ficha)}

    def _apply_complements(self, session: Dict, attr: str, normalized_value: Any) -> List[Dict[str, Any]]:
        """Deriva complement_updates para un atributo recién fijado --
        attribute_complement.csv (núcleos/hilos/frecuencia a partir de
        procesador o RAM, VRAM/tecnología a partir de GPU) más la
        derivación especial procesador_principal -> linea_procesador
        (processor_family.extract_linea_procesador), igual que
        ficha_agent.FichaAgent."""
        complement_updates = []

        comps = self.matcher.get_complements(CATEGORIA, attr, str(normalized_value))
        for comp_attr, comp_val in comps.items():
            complement_updates.append({
                "attribute": comp_attr,
                "value": comp_val,
                "source": "complement",
                "triggered_by": attr,
                "triggered_value": str(normalized_value),
            })
            session["ficha"][comp_attr] = comp_val

        if attr == "procesador_principal" and isinstance(normalized_value, str):
            linea = extract_linea_procesador(normalized_value)
            if linea and not session["ficha"].get("linea_procesador"):
                complement_updates.append({
                    "attribute": "linea_procesador",
                    "value": linea,
                    "source": "complement",
                    "triggered_by": "procesador_principal",
                    "triggered_value": normalized_value,
                })
                session["ficha"]["linea_procesador"] = linea

        return complement_updates

    def _normalize(self, attribute: str, value: Any) -> Tuple[Any, float, list]:
        meta = FILLABLE_ATTRIBUTES.get(attribute, {})
        attr_type = meta.get("type", "free")

        # Lista de valores → normalizar cada elemento individualmente
        if isinstance(value, list):
            normalized = []
            min_score = 1.0
            for item in value:
                if isinstance(item, str) and item.strip():
                    norm, score, _ = self._normalize(attribute, item)
                    normalized.append(norm)
                    min_score = min(min_score, score)
                else:
                    normalized.append(item)
            return normalized, min_score, []

        # Rango (dict con min/max) → pasar tal cual sin normalizar
        if isinstance(value, dict) and ("min" in value or "max" in value):
            return value, 1.0, []

        # Para enums y booleanos no usamos FAISS
        if attr_type in ("enum", "boolean") or not isinstance(value, str):
            return value, 1.0, []

        # Para atributos de diccionario: FAISS (ver docstring de
        # ficha_agent.FichaAgent._normalize -- strings cortas/ambiguas no
        # son seguras de normalizar por similitud semántica).
        if attr_type == "dict":
            if len(value.strip()) < MIN_NORMALIZE_LEN:
                return value, 0.0, []
            return self.matcher.normalize(CATEGORIA, attribute, value)

        return value, 1.0, []
