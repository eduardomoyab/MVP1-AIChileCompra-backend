"""
services/db.py

Motor SQLAlchemy ÚNICO y compartido por todos los servicios del backend.

Antes cada servicio (usage, access, category_session, price, cm, ...) creaba
su propio create_engine() -- 9 pools separados contra la misma base. Cada
uno abría sus propias conexiones (hasta 15 por pool), y como cada pool se
usa poco, sus conexiones quedaban ociosas hasta que el proxy de Railway las
cortaba: la siguiente consulta de ese servicio pagaba una reconexión
completa (TCP + TLS + auth, ~0,5-1 s medido). Con un solo pool las
conexiones se reusan entre todos los servicios y se mantienen calientes.

- pool_pre_ping: se mantiene -- descarta en silencio una conexión que el
  proxy cortó, en vez de fallar la consulta del usuario.
- keepalives TCP: evitan que el proxy corte conexiones ociosas.
- pool_recycle: renueva conexiones viejas antes de que alguien las corte.
- pool_use_lifo: reusa siempre la conexión más reciente (la más "viva"),
  y deja que las sobrantes expiren solas en horas de poco uso.
- application_name: identifica al MVP1 en pg_stat_activity (la base es
  compartida con otras apps).
"""

import os
import logging
import threading
from typing import Optional

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

load_dotenv()

_DB_URL = os.getenv("DATABASE_URL")
_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "5"))
_MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "10"))

_engine: Optional[Engine] = None
_lock = threading.Lock()


def get_engine() -> Optional[Engine]:
    global _engine
    if _engine is None and _DB_URL:
        with _lock:
            if _engine is None:
                _engine = create_engine(
                    _DB_URL,
                    pool_size=_POOL_SIZE,
                    max_overflow=_MAX_OVERFLOW,
                    pool_pre_ping=True,
                    pool_recycle=1800,
                    pool_use_lifo=True,
                    connect_args={
                        "connect_timeout": 10,
                        "keepalives": 1,
                        "keepalives_idle": 30,
                        "keepalives_interval": 10,
                        "keepalives_count": 3,
                        "application_name": "mvp1-backend",
                    },
                )
    return _engine


def reset_engine() -> None:
    """Descarta las conexiones del pool tras un error de conexión. El motor
    sigue siendo el mismo objeto (dispose() solo vacía el pool), así que los
    demás servicios no se ven afectados más allá de reconectar una vez."""
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception:
            pass


def warm_pool(n: int = 3) -> None:
    """Abre n conexiones al arrancar para que las primeras consultas de los
    usuarios no paguen la reconexión. Errores solo se registran."""
    engine = get_engine()
    if engine is None:
        return
    conns = []
    try:
        for _ in range(max(1, min(n, _POOL_SIZE))):
            c = engine.connect()
            c.execute(text("SELECT 1"))
            conns.append(c)
        logging.info(f"[db] Pool listo ({len(conns)} conexiones)")
    except Exception as e:
        logging.warning(f"[db] No se pudo precalentar el pool: {e}")
    finally:
        for c in conns:
            c.close()
