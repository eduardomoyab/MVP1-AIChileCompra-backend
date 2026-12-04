"""
services/ttl_cache.py

Caché en memoria con vencimiento (TTL) y "single-flight" para consultas
costosas que dependen SOLO de sus argumentos (precio de una ficha, valores
de un facet). Motivo, visto en los logs de producción: la misma consulta de
precio se ejecutaba hasta 4 veces en el mismo segundo, y el mismo facet se
pedía 3-5 veces seguidas.

- Single-flight: si llegan varias llamadas idénticas a la vez, solo la
  primera consulta la base; las demás esperan y reciben el mismo resultado.
- TTL corto: los datos de precios cambian a lo más una vez al día, así que
  unos minutos de caché no cambian lo que ve el usuario.
- Devuelve copias (deepcopy): quien llama puede modificar el resultado sin
  contaminar el caché.
- No cachea resultados vacíos (None, [], {}) -- los servicios devuelven eso
  también ante un error transitorio de la base -- ni excepciones.
- Nunca usar en funciones cuyo resultado dependa del usuario: la clave son
  solo los argumentos, y el caché es compartido por todos.
"""

import copy
import json
import threading
import time
from functools import wraps
from typing import Any, Callable, Dict, Tuple

_MAX_ENTRIES = 2000


def _make_key(args: tuple, kwargs: dict) -> str:
    return json.dumps([args, kwargs], sort_keys=True, default=str, ensure_ascii=False)


def ttl_cache(ttl_seconds: float, skip_self: bool = True) -> Callable:
    def decorator(fn: Callable) -> Callable:
        store: Dict[str, Tuple[float, Any]] = {}
        inflight: Dict[str, threading.Event] = {}
        lock = threading.Lock()

        @wraps(fn)
        def wrapper(*args, **kwargs):
            key = _make_key(args[1:] if skip_self else args, kwargs)
            while True:
                with lock:
                    hit = store.get(key)
                    if hit is not None and hit[0] > time.monotonic():
                        return copy.deepcopy(hit[1])
                    ev = inflight.get(key)
                    if ev is None:
                        ev = threading.Event()
                        inflight[key] = ev
                        owner = True
                    else:
                        owner = False
                if owner:
                    break
                # Otra llamada idéntica ya está consultando: esperar su
                # resultado (máx. 60 s) y volver a mirar el caché. Si esa
                # llamada falló o dio None, se reintenta como dueña.
                ev.wait(60)

            try:
                result = fn(*args, **kwargs)
                if result:  # None/[]/{} no se cachean: pueden venir de un error transitorio
                    with lock:
                        if len(store) >= _MAX_ENTRIES:
                            now = time.monotonic()
                            for k in [k for k, v in store.items() if v[0] <= now]:
                                store.pop(k, None)
                            if len(store) >= _MAX_ENTRIES:
                                store.clear()
                        store[key] = (time.monotonic() + ttl_seconds, copy.deepcopy(result))
                return result
            finally:
                with lock:
                    inflight.pop(key, None)
                ev.set()

        return wrapper

    return decorator
