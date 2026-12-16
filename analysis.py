"""Motor de análisis: métricas de riesgo/rentabilidad y puntuación por horizonte.

Funciones puras sobre pandas.Series de precios de cierre (sin red), para poder testearlas.
"""
import numpy as np
import pandas as pd

RF = 0.03  # tasa libre de riesgo anual usada en Sharpe/Sortino
RISK_LEVELS = ["Muy bajo", "Bajo", "Medio", "Alto", "Muy alto"]
PROFILE_MAX_RISK = {"Conservador": 2, "Moderado": 3, "Agresivo": 5}
HORIZONS = {
    "Corto plazo (< 1 año)": "corto",
    "Medio plazo (1-5 años)": "medio",
    "Largo plazo (> 5 años)": "largo",
}


def _ret(p, days):
    """Rentabilidad de los últimos `days` días naturales, None si no hay historial suficiente."""
    past = p[p.index <= p.index[-1] - pd.Timedelta(days=days)]
    return None if past.empty else p.iloc[-1] / past.iloc[-1] - 1


def _cagr(p, years):
    r = _ret(p, int(365.25 * years))
    return None if r is None else (1 + r) ** (1 / years) - 1


def rsi(p, n=14):
    d = p.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def metrics(p, bench=None, periods=252):
    """Métricas clave. `periods` = sesiones por año (252 bolsa, 365 cripto)."""
    p = p.dropna()
    r = p.pct_change().dropna()
    r1y = r[r.index > r.index[-1] - pd.Timedelta(days=365)]
    vol = r1y.std() * np.sqrt(periods)
    mean = r1y.mean() * periods
    downside = r1y[r1y < 0].std() * np.sqrt(periods)
    sma = lambda n: p.rolling(n).mean().iloc[-1] if len(p) >= n else None

    beta = None
    if bench is not None:
        both = pd.concat([r1y, bench.dropna().pct_change()], axis=1, join="inner").dropna()
        if len(both) > 30:
            beta = both.cov().iloc[0, 1] / both.iloc[:, 1].var()

    return {
        "precio": p.iloc[-1],
        "r_1m": _ret(p, 30), "r_3m": _ret(p, 91), "r_6m": _ret(p, 182), "r_1a": _ret(p, 365),
        "cagr_3a": _cagr(p, 3), "cagr_5a": _cagr(p, 5),
        "volatilidad": vol,
        "sharpe": (mean - RF) / vol if vol else None,
        "sortino": (mean - RF) / downside if downside else None,
        "max_dd": (p / p.cummax() - 1).min(),
        "var95": -np.percentile(r1y, 5),
        "beta": beta,
        "rsi": rsi(p).iloc[-1],
        "sma20": sma(20), "sma50": sma(50), "sma200": sma(200),
    }


def risk_level(m):
    """Nivel 1-5 según volatilidad anual; una caída histórica > 50 % fuerza al menos 'Alto'."""
    lvl = sum(m["volatilidad"] > t for t in (0.10, 0.18, 0.28, 0.45)) + 1
    return max(lvl, 4) if m["max_dd"] < -0.5 else lvl


def score_horizon(m, horizon, fund=None):
    """Puntuación 0-100 de idoneidad para el horizonte + motivos (texto, puntos)."""
    s, why = 50, []

    def add(cond, pts, yes, no=None):
        nonlocal s
        if cond:
            s += pts
            why.append((yes, pts))
        elif no:
            s -= pts
            why.append((no, -pts))

    px = m["precio"]
    if horizon == "corto":
        if m["r_1m"] is not None:
            add(m["r_1m"] > 0, 10, "Momento positivo último mes", "Momento negativo último mes")
        if m["r_3m"] is not None:
            add(m["r_3m"] > 0, 10, "Tendencia positiva 3 meses", "Tendencia negativa 3 meses")
        if m["sma20"]:
            add(px > m["sma20"], 8, "Precio sobre media de 20 sesiones", "Precio bajo media de 20 sesiones")
        if m["sma50"]:
            add(px > m["sma50"], 7, "Precio sobre media de 50 sesiones", "Precio bajo media de 50 sesiones")
        add(m["rsi"] > 70, -10, f"RSI {m['rsi']:.0f}: sobrecompra, riesgo de corrección")
        add(m["rsi"] < 30, 5, f"RSI {m['rsi']:.0f}: sobreventa, posible rebote (arriesgado)")
        add(40 <= m["rsi"] <= 65, 5, f"RSI {m['rsi']:.0f}: zona sana")
        add(m["volatilidad"] > 0.45, -10, "Volatilidad muy alta para operar a corto")
    elif horizon == "medio":
        if m["r_6m"] is not None:
            add(m["r_6m"] > 0, 10, "Rentabilidad positiva 6 meses", "Rentabilidad negativa 6 meses")
        if m["r_1a"] is not None:
            add(m["r_1a"] > 0, 10, "Rentabilidad positiva 12 meses", "Rentabilidad negativa 12 meses")
        if m["sma200"]:
            add(px > m["sma200"], 12, "Precio sobre media de 200 (tendencia alcista)",
                "Precio bajo media de 200 (tendencia bajista)")
            add(m["sma50"] > m["sma200"], 8, "Cruce dorado (media 50 > media 200)",
                "Cruce de la muerte (media 50 < media 200)")
        if m["sharpe"] is not None:
            add(m["sharpe"] > 1, 10, f"Sharpe {m['sharpe']:.2f}: buena rentabilidad por riesgo")
            add(m["sharpe"] < 0, -10, f"Sharpe {m['sharpe']:.2f}: no compensa el riesgo")
    else:  # largo
        g = m["cagr_5a"] if m["cagr_5a"] is not None else m["cagr_3a"]
        if g is not None:
            add(g > 0.10, 15, f"Crecimiento anual compuesto {g:.1%}: excelente")
            add(0.05 < g <= 0.10, 8, f"Crecimiento anual compuesto {g:.1%}: sólido")
            add(g < 0, -15, f"Crecimiento anual compuesto {g:.1%}: destruye valor")
        if m["sharpe"] is not None:
            add(m["sharpe"] > 0.8, 8, f"Sharpe {m['sharpe']:.2f}: eficiente")
        add(m["max_dd"] < -0.5, -10, f"Caída máxima {m['max_dd']:.0%}: requiere mucho estómago")
        f = fund or {}
        pe, roe, de = f.get("trailingPE"), f.get("returnOnEquity"), f.get("debtToEquity")
        margin, dy = f.get("profitMargins"), f.get("dividendYield")
        if pe is not None:
            add(0 < pe < 25, 6, f"PER {pe:.1f}: valoración razonable")
            add(pe > 40, -6, f"PER {pe:.1f}: valoración exigente")
            add(pe <= 0, -8, "Empresa en pérdidas (PER negativo)")
        if roe is not None:
            add(roe > 0.15, 6, f"ROE {roe:.0%}: alta rentabilidad sobre fondos propios")
        if de is not None:  # yfinance lo da en %
            add(de > 200, -6, f"Deuda/Patrimonio {de:.0f}%: apalancamiento alto")
        if margin is not None:
            add(margin > 0.10, 5, f"Margen neto {margin:.0%}: negocio rentable")
        if dy:  # yfinance >= 0.2.50 lo da en % (0.31 = 0,31 %)
            add(dy > 2, 4, f"Dividendo {dy:.1f}%: genera rentas")

    return int(np.clip(s, 0, 100)), why


def verdict(score):
    if score >= 65:
        return "Favorable"
    return "Neutral" if score >= 45 else "Desfavorable"


def portfolio_metrics(prices, weights, periods=252):
    """Métricas de una cartera con pesos constantes. prices: DataFrame (columnas = tickers)."""
    prices = prices.ffill()
    # solo días hábiles: el movimiento cripto del finde se acumula en el lunes en vez de diluir la volatilidad
    r = prices[prices.index.dayofweek < 5].pct_change().dropna()
    port = (1 + (r * pd.Series(weights)).sum(axis=1)).cumprod()
    return metrics(port, periods=periods), r.corr()
