"""
currency_service.py

Tipo de cambio USD → CLP: API oficial del Banco Central de Chile (serie del
dólar observado, F073.TCO.PRE.Z.D) si hay BCCH_API_TOKEN, con mindicador.cl
(API pública, sin key) como respaldo -- o como única fuente si no hay
BCCH_API_TOKEN configurado (gratuito, se obtiene registrándose en
si3.bcentral.cl -- ver _fetch_bcch).

Los precios de Convenio Marco (PrecioCM) vienen en USD; se usa este valor
para mostrarlos en CLP, consistente con PrecioCA.

Cacheado en memoria y renovado por un hilo de fondo (ver _refresher_loop):
ningún request de usuario espera a las APIs externas. Si ambas fuentes fallan, se reutiliza el último valor conocido
(aunque haya vencido el TTL); si nunca hubo un valor exitoso, se usa un
fallback estático, dejando constancia en el log de que es una estimación.
"""

import os
import json
import time
import logging
import threading
import urllib.parse
import urllib.request
from datetime import date, timedelta
from typing import Optional, Tuple

_URL = "https://mindicador.cl/api/dolar"
_TTL_SECONDS = int(os.getenv("FX_CACHE_TTL_SECONDS", str(6 * 3600)))
_TIMEOUT = 8

# Si un intento falla (ej. el EOF/SSL real que se ve en los logs --
# mindicador.cl cerrando la conexión a mitad del handshake, típico de un
# corte transitorio), no reintentar la API en CADA llamada -- estimate()
# de precio llama esto por cada ficha calculada, y sin este freno cada una
# pagaba el timeout completo (hasta 8s) y repetía el mismo warning.
_FAIL_RETRY_SECONDS = int(os.getenv("FX_RETRY_AFTER_FAIL_SECONDS", str(5 * 60)))

# Fallback usado solo si NINGUNA fuente (mindicador.cl ni Banco Central)
# respondió exitosamente.
_FALLBACK_RATE = float(os.getenv("FX_FALLBACK_USD_CLP", "950"))

# ── Respaldo: Banco Central de Chile ────────────────────────────────────
_BCCH_URL = "https://si3.bcentral.cl/SieteRestWS/SieteRestWS.ashx"
_BCCH_SERIES = "F073.TCO.PRE.Z.D"  # dólar observado, serie diaria oficial
_BCCH_TOKEN = os.getenv("BCCH_API_TOKEN", "").strip()

_cache: Optional[Tuple[float, str]] = None  # (valor, fecha)
_cache_ts: float = 0.0
_last_attempt_ts: float = 0.0


def _fetch_mindicador(timeout: float = _TIMEOUT, attempts: int = 2) -> Optional[Tuple[float, str]]:
    # Un reintento único y silencioso antes de darse por vencido -- el error
    # real observado (SSL EOF a mitad de handshake) suele ser un corte de
    # conexión transitorio, no un bloqueo permanente, y resolverse solo en
    # el segundo intento es mucho más común que una falla real de la API.
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(_URL, headers={"User-Agent": "AsistenteCompraAgil/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            serie = data.get("serie") or []
            if not serie:
                return None
            valor = float(serie[0]["valor"])
            fecha = str(serie[0].get("fecha", ""))[:10]
            return valor, fecha
        except Exception as e:
            if attempt < attempts - 1:
                continue
            logging.warning(f"[currency] Error consultando mindicador.cl: {e}")
            return None


def _fetch_bcch(timeout: float = _TIMEOUT) -> Optional[Tuple[float, str]]:
    """Respaldo oficial si mindicador.cl no responde. Requiere BCCH_API_TOKEN
    (token gratuito -- registrarse en si3.bcentral.cl, sección "Acceso API",
    para conseguirlo). Sin el token configurado, se omite en silencio: no es
    una falla, mindicador.cl sigue siendo la fuente primaria y este respaldo
    es opcional.

    Pide los últimos 10 días de la serie (no solo "hoy") porque el dólar
    observado es un dato de día hábil -- en fin de semana/feriado no hay
    observación para la fecha exacta, y se toma la más reciente con
    statusCode "OK"."""
    if not _BCCH_TOKEN:
        return None
    try:
        last = date.today()
        first = last - timedelta(days=10)
        params = {
            "token": _BCCH_TOKEN,
            "function": "GetSeries",
            "timeseries": _BCCH_SERIES,
            "firstdate": first.isoformat(),
            "lastdate": last.isoformat(),
        }
        url = f"{_BCCH_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "AsistenteCompraAgil/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        # El .ashx del Banco Central no declara UTF-8 (es un handler .NET
        # clásico) -- responde en Latin-1/CP1252, así que un campo con
        # tilde (ej. "Descripción") rompe un decode("utf-8") directo (error
        # real observado: byte 0xf3, que es "ó" en Latin-1, no UTF-8 válido).
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        data = json.loads(text)
        if data.get("Codigo") != 0:
            return None
        obs = (data.get("Series") or {}).get("Obs") or []
        for o in reversed(obs):
            if o.get("statusCode") != "OK":
                continue
            try:
                valor = float(o["value"])
            except (TypeError, ValueError):
                continue
            d, m, y = str(o.get("indexDateString", "")).split("-")
            return valor, f"{y}-{m}-{d}"
        return None
    except Exception as e:
        logging.warning(f"[currency] Error consultando Banco Central (respaldo): {e}")
        return None


def _fetch() -> Optional[Tuple[float, str]]:
    """Banco Central primero si hay BCCH_API_TOKEN (fuente oficial del dólar
    observado, y responde en ~0,1 s); mindicador.cl como respaldo (replica
    ese mismo dato, pero en la práctica se cae seguido: timeouts de 20 s
    observados en producción y en local). Sin token, solo mindicador.cl,
    igual que antes. Si ninguna responde, None -- get_usd_clp() sigue con el
    último valor conocido."""
    result = _fetch_bcch()
    if result is not None:
        return result
    result = _fetch_mindicador()
    if result is not None:
        if _BCCH_TOKEN:
            logging.info("[currency] Banco Central no disponible -- usando respaldo mindicador.cl")
        return result
    return None


# Valor más viejo que esto deja una alerta en el log (fin de semana largo o
# feriado no alcanzan: el dólar observado igual se publica cada día hábil).
_STALE_WARN_SECONDS = int(os.getenv("FX_STALE_WARN_SECONDS", str(48 * 3600)))
# Máximo que un request espera el PRIMER valor (servidor recién arrancado,
# la consulta de fondo todavía en curso). Después nunca se espera.
_FIRST_FETCH_TIMEOUT = 3

_lock = threading.Lock()
_has_value = threading.Event()  # se activa con el primer valor real
_refresher_started = False
_last_stale_warn_ts: float = 0.0
_first_wait_done = False


def _refresh() -> bool:
    """Consulta las fuentes y actualiza el caché. True si consiguió valor."""
    global _cache, _cache_ts, _last_attempt_ts
    _last_attempt_ts = time.time()
    fresh = _fetch()
    if fresh is None:
        return False
    with _lock:
        _cache = fresh
        _cache_ts = time.time()
    _has_value.set()
    return True


def _refresher_loop() -> None:
    """Hilo de fondo: renueva el valor cuando vence el TTL y, si la fuente
    falla, reintenta cada _FAIL_RETRY_SECONDS sin rendirse nunca. Así ningún
    request de usuario espera a mindicador.cl (antes, al vencer el TTL, el
    request que caía ahí esperaba hasta 2 x 8 s: el "precio de 16 s")."""
    global _last_stale_warn_ts
    while True:
        try:
            now = time.time()
            age = now - _cache_ts if _cache is not None else None
            due = age is None or age >= _TTL_SECONDS
            if due and (now - _last_attempt_ts) >= _FAIL_RETRY_SECONDS:
                if not _refresh() and _cache is not None:
                    logging.warning("[currency] No se pudo renovar el dólar -- se sigue usando el último valor (reintento en 5 min)")
            if _cache is not None and (now - _cache_ts) > _STALE_WARN_SECONDS and (now - _last_stale_warn_ts) > 3600:
                _last_stale_warn_ts = now
                logging.warning(f"[currency] El valor del dólar tiene más de {_STALE_WARN_SECONDS // 3600} h sin renovarse (fecha {_cache[1]})")
        except Exception as e:  # el hilo nunca debe morir
            logging.warning(f"[currency] Error en la renovación de fondo: {e}")
        time.sleep(60)


def _start_refresher() -> None:
    global _refresher_started
    with _lock:
        if _refresher_started:
            return
        _refresher_started = True
    threading.Thread(target=_refresher_loop, name="fx-refresher", daemon=True).start()


def get_usd_clp() -> Tuple[float, str, bool]:
    """
    Devuelve (valor_clp_por_usd, fecha, is_fallback) SIN esperar a la red:
    siempre el último valor conocido; el hilo de fondo lo mantiene al día.
    Única excepción: si el servidor aún no tiene ningún valor (recién
    arrancó y la primera consulta de fondo no terminó), la espera máx. 3 s.
    Si tampoco resulta, fallback estático marcado como estimación.
    """
    _start_refresher()
    if _cache is not None:
        return _cache[0], _cache[1], False

    global _first_wait_done
    if not _first_wait_done:
        _first_wait_done = True  # se espera una sola vez por arranque, nunca en cada request
        if _has_value.wait(_FIRST_FETCH_TIMEOUT) and _cache is not None:
            return _cache[0], _cache[1], False

    logging.warning(f"[currency] Sin valor previo — usando fallback estático {_FALLBACK_RATE} CLP/USD")
    return _FALLBACK_RATE, "", True


def warmup() -> None:
    _start_refresher()
