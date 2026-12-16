"""Origen de las posiciones de la cartera.

Hoy: carga manual o CSV. Para conectar un broker real, añade una función que devuelva
un DataFrame con POSITION_COLUMNS (p. ej. Alpaca: GET /v2/positions; IBKR: Client Portal
/portfolio/{accountId}/positions) y úsala en la pestaña "Mi cartera" de app.py.
"""
import io
import os
from pathlib import Path

import pandas as pd

POSITION_COLUMNS = ["Cartera", "Ticker", "Tipo", "Cantidad", "Precio compra", "Moneda compra"]
REQUIRED_COLUMNS = ["Ticker", "Tipo", "Cantidad", "Precio compra"]
DEFAULT_PORTFOLIO = "Principal"
ASSET_TYPES = ["Acciones", "ETF y fondos", "Cripto", "Divisas", "Materias primas"]
PORTFOLIO_FILE = Path(__file__).with_name("cartera.csv")  # la cartera guardada vive junto a la app


def empty_positions():
    return pd.DataFrame({"Cartera": pd.Series(dtype="str"), "Ticker": pd.Series(dtype="str"),
                         "Tipo": pd.Series(dtype="str"), "Cantidad": pd.Series(dtype="float"),
                         "Precio compra": pd.Series(dtype="float"), "Moneda compra": pd.Series(dtype="str")})


def from_csv(file):
    df = pd.read_csv(file)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en el CSV: {', '.join(sorted(missing))}")
    if "Cartera" not in df:
        df["Cartera"] = DEFAULT_PORTFOLIO
    if "Moneda compra" not in df:  # vacío = la moneda en que cotiza el activo
        df["Moneda compra"] = None
    df["Cartera"] = df["Cartera"].fillna(DEFAULT_PORTFOLIO).astype(str)
    df["Moneda compra"] = df["Moneda compra"].astype("object").where(df["Moneda compra"].notna(), None)
    df = df[POSITION_COLUMNS].dropna(subset=["Ticker"])
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["Tipo"] = df["Tipo"].where(df["Tipo"].isin(ASSET_TYPES), "Acciones")
    df["Cantidad"] = pd.to_numeric(df["Cantidad"], errors="coerce")
    df["Precio compra"] = pd.to_numeric(df["Precio compra"], errors="coerce")
    return df.reset_index(drop=True)


OPS_FILE = PORTFOLIO_FILE.with_name("operaciones.csv")  # historial de compras y ventas
BACKUP_FILE = PORTFOLIO_FILE.with_name("cartera_anterior.csv")  # estado antes de la última operación (deshacer)
OPS_COLUMNS = ["Fecha", "Operación", "Cartera", "Ticker", "Cantidad", "Precio", "Moneda", "Resultado"]


def _match(df, cartera, ticker):
    return (df["Cartera"] == cartera) & (df["Ticker"] == ticker)


def apply_buy(df, cartera, ticker, tipo, qty, price, ccy):
    """Añade una compra. Si ya existe la posición en esa cartera, suma la cantidad y recalcula el precio medio.
    `price` va en `ccy`; si la posición existente tiene otra moneda de compra, el llamador debe convertirlo antes."""
    if qty <= 0 or price <= 0:
        raise ValueError("La cantidad y el precio deben ser mayores que 0.")
    df = df.reindex(columns=POSITION_COLUMNS).reset_index(drop=True)
    m = _match(df, cartera, ticker)
    if m.any():
        i = m.idxmax()
        q0, p0 = float(df.at[i, "Cantidad"]), df.at[i, "Precio compra"]
        p0 = price if pd.isna(p0) else float(p0)
        df.at[i, "Cantidad"] = q0 + qty
        df.at[i, "Precio compra"] = (q0 * p0 + qty * price) / (q0 + qty)
        return df
    row = pd.DataFrame([[cartera, ticker, tipo, qty, price, ccy]], columns=POSITION_COLUMNS)
    return pd.concat([df, row], ignore_index=True) if not df.empty else row


def apply_sell(df, cartera, ticker, qty, price):
    """Resta una venta (parcial o total). Devuelve (df, resultado realizado en la moneda de compra)."""
    df = df.reindex(columns=POSITION_COLUMNS).reset_index(drop=True)
    m = _match(df, cartera, ticker)
    if not m.any():
        raise ValueError(f"No tienes {ticker} en {cartera}.")
    i = m.idxmax()
    held = float(df.at[i, "Cantidad"])
    if qty <= 0 or qty > held * (1 + 1e-9):
        raise ValueError(f"Cantidad no válida: tienes {held:g}.".replace(".", ","))
    avg = df.at[i, "Precio compra"]
    result = (price - float(avg)) * qty if pd.notna(avg) else None
    if qty >= held * (1 - 1e-9):  # venta total
        df = df.drop(index=i).reset_index(drop=True)
    else:
        df.at[i, "Cantidad"] = held - qty  # el precio medio no cambia al vender
    return df, result


# --- Almacenamiento: archivos CSV en local; base de datos MySQL si existe DATABASE_URL (en la nube) ---
# DATABASE_URL = mysql://usuario@servidor:3306/basededatos y la contraseña aparte en DB_PASSWORD (así los símbolos no rompen la URL).
# Cada "archivo" (cartera.csv, operaciones.csv, cartera_anterior.csv) se guarda como una fila de la tabla `archivos`.
DB_URL = os.environ.get("DATABASE_URL")  # Streamlit Cloud pasa sus "Secrets" de primer nivel como variables de entorno


def _sql(query, args=(), fetch=False):
    import pymysql  # solo hace falta en la nube
    from urllib.parse import unquote, urlparse
    u = urlparse(DB_URL)
    conn = pymysql.connect(host=u.hostname, port=u.port or 3306, user=unquote(u.username), password=os.environ.get("DB_PASSWORD") or unquote(u.password or ""),
                           database=u.path.lstrip("/"), charset="utf8mb4", autocommit=True, connect_timeout=10)
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE TABLE IF NOT EXISTS archivos (nombre VARCHAR(100) PRIMARY KEY, contenido LONGTEXT NOT NULL)"
                        " CHARACTER SET utf8mb4")
            cur.execute(query, args)
            return cur.fetchone() if fetch else None
    finally:
        conn.close()

def _get(path):
    """Texto guardado, o None si no existe."""
    if DB_URL:
        row = _sql("SELECT contenido FROM archivos WHERE nombre = %s", (Path(path).name,), fetch=True)
        return row[0] if row else None
    return Path(path).read_text(encoding="utf-8") if Path(path).exists() else None


def _put(path, df):
    text = df.to_csv(index=False)
    if DB_URL:
        _sql("INSERT INTO archivos (nombre, contenido) VALUES (%s, %s) "
             "ON DUPLICATE KEY UPDATE contenido = VALUES(contenido)", (Path(path).name, text))
        return
    tmp = Path(path).with_suffix(".tmp")  # escribe aparte y renombra: un corte no deja el archivo a medias
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _delete(path):
    if DB_URL:
        _sql("DELETE FROM archivos WHERE nombre = %s", (Path(path).name,))
    else:
        Path(path).unlink(missing_ok=True)


def record_operation(new_df, op, path=PORTFOLIO_FILE, ops_path=None, backup_path=None):
    """Guarda la cartera nueva, deja copia de la anterior (para deshacer) y anota la operación."""
    path = Path(path)
    ops_path = Path(ops_path) if ops_path else path.with_name(OPS_FILE.name)
    backup_path = Path(backup_path) if backup_path else path.with_name(BACKUP_FILE.name)
    _put(backup_path, load_positions(path))
    save_positions(new_df, path)
    ops = load_operations(ops_path)
    _put(ops_path, pd.concat([ops, pd.DataFrame([op], columns=OPS_COLUMNS)], ignore_index=True))


def undo_last(path=PORTFOLIO_FILE, ops_path=None, backup_path=None):
    """Deshace la última operación (solo una). Devuelve la operación deshecha o None."""
    path = Path(path)
    ops_path = Path(ops_path) if ops_path else path.with_name(OPS_FILE.name)
    backup_path = Path(backup_path) if backup_path else path.with_name(BACKUP_FILE.name)
    backup, ops = _get(backup_path), load_operations(ops_path)
    if backup is None or ops.empty:
        return None
    save_positions(from_csv(io.StringIO(backup)), path)
    _delete(backup_path)
    _put(ops_path, ops.iloc[:-1])
    return ops.iloc[-1].to_dict()


def load_operations(ops_path=OPS_FILE):
    text = _get(ops_path)
    return pd.read_csv(io.StringIO(text)) if text else pd.DataFrame(columns=OPS_COLUMNS)


def load_positions(path=PORTFOLIO_FILE):
    """Cartera guardada, o vacía si aún no hay ninguna."""
    text = _get(path)
    return from_csv(io.StringIO(text)) if text else empty_positions()


def save_positions(df, path=PORTFOLIO_FILE):
    """Guarda solo las filas completas (con ticker y cantidad)."""
    clean = df.reindex(columns=POSITION_COLUMNS).dropna(subset=["Ticker", "Cantidad"])
    clean = clean[clean["Ticker"].astype(str).str.strip() != ""]
    _put(path, clean)
    return len(clean)