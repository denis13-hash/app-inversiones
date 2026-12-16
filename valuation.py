"""Análisis fundamental y valoración (funciones puras, testeables sin red).

Entradas: estados financieros de yfinance (DataFrames con filas = partidas, columnas = fechas).
"""
import numpy as np
import pandas as pd

ERP = 0.055  # prima de riesgo del mercado
TERMINAL_GROWTH = 0.025
PROFILE_CAP = {"Conservador": 0.05, "Moderado": 0.08, "Agresivo": 0.12}  # tope por posición
TARGET_VOL = 0.25  # por encima de esta volatilidad se reduce el tamaño de la posición

# clave: (etiqueta, tipo de formato: "m" millones, "p" porcentaje, "n" número, "x" veces)
METRICS = {
    "ingresos": ("Ingresos", "m"), "crec_ingresos": ("Crecimiento interanual", "p"),
    "ebitda": ("EBITDA", "m"), "ebit": ("EBIT", "m"), "beneficio": ("Beneficio neto", "m"),
    "margen_bruto": ("Margen bruto", "p"), "margen_operativo": ("Margen operativo", "p"),
    "bpa": ("Beneficio por acción (BPA)", "n"), "crec_bpa": ("Crecimiento BPA", "p"),
    "fcf": ("Flujo de caja libre", "m"), "deuda_neta": ("Deuda neta", "m"),
    "deuda_ebitda": ("Deuda neta / EBITDA", "x"), "caja": ("Caja e inversiones c/p", "m"),
    "ratio_corriente": ("Liquidez (ratio corriente)", "x"), "roe": ("ROE", "p"), "roic": ("ROIC", "p"),
    "payout": ("Payout (dividendos / beneficio)", "p"),
}


def _get(s, *names):
    """Primer valor no nulo entre varias partidas posibles (cada empresa usa nombres distintos)."""
    if s is None:
        return None
    for n in names:
        if n in s.index and pd.notna(s[n]):
            return float(s[n])
    return None


def _div(a, b):
    return a / b if a is not None and b not in (None, 0) else None


def year_metrics(i, b, c):
    """Métricas de un ejercicio. i/b/c: Series de cuenta de resultados, balance y flujos."""
    rev = _get(i, "Total Revenue", "Operating Revenue")
    ebit = _get(i, "EBIT", "Operating Income")
    dep = _get(i, "Reconciled Depreciation") or _get(c, "Depreciation And Amortization", "Depreciation Amortization Depletion")
    ebitda = _get(i, "EBITDA", "Normalized EBITDA") or (ebit + dep if ebit is not None and dep else None)
    ni = _get(i, "Net Income Common Stockholders", "Net Income")
    shares = _get(i, "Diluted Average Shares", "Basic Average Shares") or _get(b, "Ordinary Shares Number", "Share Issued")
    ocf, capex = _get(c, "Operating Cash Flow"), _get(c, "Capital Expenditure")
    fcf = _get(c, "Free Cash Flow") or (ocf + capex if ocf is not None and capex is not None else None)
    debt = _get(b, "Total Debt")
    cash = _get(b, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")
    net_debt = debt - cash if debt is not None and cash is not None else None
    equity = _get(b, "Stockholders Equity", "Common Stock Equity")
    tax = _get(i, "Tax Rate For Calcs") or _div(_get(i, "Tax Provision"), _get(i, "Pretax Income")) or 0.21
    tax = min(max(tax, 0), 0.5)
    invested = equity + net_debt if equity is not None and net_debt is not None else None
    divs = _get(c, "Cash Dividends Paid", "Common Stock Dividend Paid")
    return {
        "ingresos": rev, "ebitda": ebitda, "ebit": ebit, "beneficio": ni,
        "margen_bruto": _div(_get(i, "Gross Profit"), rev),
        "margen_operativo": _div(_get(i, "Operating Income") or ebit, rev),
        "bpa": _get(i, "Diluted EPS", "Basic EPS") or _div(ni, shares),
        "fcf": fcf, "deuda_neta": net_debt, "deuda_ebitda": _div(net_debt, ebitda) if ebitda and ebitda > 0 else None,
        "caja": cash, "ratio_corriente": _div(_get(b, "Current Assets"), _get(b, "Current Liabilities")),
        "roe": _div(ni, equity) if equity and equity > 0 else None,
        "roic": _div(ebit * (1 - tax), invested) if ebit is not None and invested and invested > 0 else None,
        "payout": _div(-divs, ni) if divs is not None and ni and ni > 0 else None,
        # auxiliares (no se muestran en la tabla)
        "_acciones": shares, "_patrimonio": equity, "_deuda": debt, "_intereses": _get(i, "Interest Expense"),
        "_activo": _get(b, "Total Assets"), "_pasivo": _get(b, "Total Liabilities Net Minority Interest"),
        "_fondo_maniobra": _get(b, "Working Capital"), "_reservas": _get(b, "Retained Earnings"), "_impuesto": tax,
        "_capex": capex, "_ocf": ocf,
    }


def ttm(q):
    """Suma de los últimos 4 trimestres, o None si no hay 4."""
    if q is None or q.empty or q.shape[1] < 4:
        return None
    last4 = q.iloc[:, :4]  # yfinance ordena de más reciente a más antiguo
    out = last4.sum(axis=1, min_count=4)
    for row in q.index:  # acciones y tipos no se suman: último trimestre / media
        if "Shares" in row:
            out[row] = last4.loc[row].iloc[0]
        elif "Rate" in row:
            out[row] = last4.loc[row].mean()
    return out


def fundamentals(is_, bs, cf, q_is=None, q_cf=None, years=4):
    """DataFrame: filas = claves de METRICS (+ auxiliares), columnas = años (antiguo->reciente) + 'Últ. 12 m'."""
    cols = {}
    for d in sorted(is_.columns)[-years:]:
        b = bs[d] if d in bs.columns else None
        c = cf[d] if d in cf.columns else None
        cols[str(d.year)] = year_metrics(is_[d], b, c)
    df = pd.DataFrame(cols)
    for key, base in (("crec_ingresos", "ingresos"), ("crec_bpa", "bpa")):
        s = df.loc[base].astype(float)
        df.loc[key] = (s / s.shift(1) - 1).where(s.shift(1) > 0)  # crecimiento sobre base negativa no tiene sentido
    qi, qc = ttm(q_is), ttm(q_cf)
    if qi is not None and len(cols):
        # flujos de los últimos 4 trimestres + último balance anual
        df["Últ. 12 m"] = pd.Series(year_metrics(qi, bs[sorted(bs.columns)[-1]] if not bs.empty else None, qc))
    return df.astype(float)


def latest(df, key):
    """Último valor disponible de una métrica (prioriza 'Últ. 12 m')."""
    s = df.loc[key].dropna() if key in df.index else pd.Series(dtype=float)
    return None if s.empty else float(s.iloc[-1])


def cagr(series):
    s = series.dropna()
    if len(s) < 2 or s.iloc[0] <= 0 or s.iloc[-1] <= 0:
        return None
    return (s.iloc[-1] / s.iloc[0]) ** (1 / (len(s) - 1)) - 1


def dividends_by_year(div, years=6):
    """Dividendo por acción por año natural y su crecimiento."""
    if div is None or div.empty:
        return pd.DataFrame(columns=["Año", "Dividendo por acción", "Crecimiento"])
    s = div.groupby(div.index.year).sum().tail(years)
    return pd.DataFrame({"Año": s.index.astype(str), "Dividendo por acción": s.values,
                         "Crecimiento": s.pct_change().values})


FINANCIAL_SKIP = {"ebitda", "ebit", "margen_bruto", "margen_operativo", "fcf", "deuda_neta", "deuda_ebitda",
                  "caja", "ratio_corriente", "roic"}  # en bancos/aseguradoras la deuda es su materia prima


def comment(df, financial=False):
    """Lecturas clave en texto: lista de (texto, 'bien'|'mal'|'alerta')."""
    out = []
    if financial:
        df = df.drop(index=[k for k in FINANCIAL_SKIP if k in df.index])
    annual = df[[c for c in df.columns if c != "Últ. 12 m"]]
    g = cagr(annual.loc["ingresos"])
    if g is not None:
        out.append((f"Ingresos crecen al {g:.1%} anual compuesto", "bien" if g > 0.05 else "mal" if g < 0 else "alerta"))
    for key, name in (("margen_operativo", "margen operativo"), ("margen_bruto", "margen bruto")):
        if key not in annual.index:
            continue
        s = annual.loc[key].dropna()
        if len(s) >= 2:
            d = s.iloc[-1] - s.iloc[0]
            if abs(d) >= 0.01:
                out.append((f"El {name} {'mejora' if d > 0 else 'empeora'} {abs(d) * 100:.1f} puntos ({s.iloc[0]:.1%} → {s.iloc[-1]:.1%})",
                            "bien" if d > 0 else "mal"))
    fcf, ni = latest(df, "fcf"), latest(df, "beneficio")
    if fcf is not None and fcf < 0:
        out.append(("Flujo de caja libre negativo: la empresa consume caja", "alerta"))
    elif fcf and ni and ni > 0 and fcf / ni < 0.7:
        out.append((f"Solo convierte el {fcf / ni:.0%} del beneficio en caja: revisa la calidad del beneficio", "alerta"))
    de = latest(df, "deuda_ebitda")
    if de is not None:
        out.append((f"Deuda neta / EBITDA de {de:.1f}x", "alerta" if de > 3 else "bien" if de < 1.5 else "mal"))
    cr = latest(df, "ratio_corriente")
    if cr is not None and cr < 1:
        out.append((f"Liquidez ajustada: ratio corriente {cr:.2f} (< 1)", "alerta"))
    roic = latest(df, "roic")
    if roic is not None:
        out.append((f"ROIC del {roic:.1%}: {'crea' if roic > 0.10 else 'no crea'} valor sobre un coste de capital típico del 8-10 %",
                    "bien" if roic > 0.10 else "mal"))
    roe = latest(df, "roe")
    if roe is not None and roe < 0:
        out.append(("ROE negativo: la empresa pierde dinero sobre sus fondos propios", "alerta"))
    payout = latest(df, "payout")
    if payout is not None and payout > 1:
        out.append((f"Payout del {payout:.0%}: reparte más de lo que gana, dividendo en riesgo", "alerta"))
    return out


# ---------------- Valoración ----------------

def wacc(rf, beta, equity_value, debt=None, interest=None, tax=0.21, erp=ERP):
    """Coste medio ponderado del capital. Coste de los fondos propios por CAPM."""
    ke = rf + (beta if beta is not None else 1.0) * erp
    if not debt or not equity_value or debt <= 0:
        return ke
    kd = min(max(abs(interest) / debt if interest else rf + 0.015, rf), rf + 0.08)
    w = equity_value / (equity_value + debt)
    return w * ke + (1 - w) * kd * (1 - tax)


def dcf(fcf0, growth, rate, net_debt, shares, years=5, terminal_growth=TERMINAL_GROWTH):
    """Valor por acción descontando flujos de caja libre (modelo de Gordon para el valor terminal)."""
    if not fcf0 or fcf0 <= 0 or not shares or rate <= terminal_growth:
        return None
    flows = [fcf0 * (1 + growth) ** t for t in range(1, years + 1)]
    pv = sum(f / (1 + rate) ** t for t, f in enumerate(flows, 1))
    tv = flows[-1] * (1 + terminal_growth) / (rate - terminal_growth)
    return (pv + tv / (1 + rate) ** years - (net_debt or 0)) / shares


def scenario_value(revenue0, growth, fcf_margin, rate, exit_multiple, net_debt, shares, years=5):
    """Valor por acción en un escenario: ventas crecen a `growth`, FCF = ventas * margen, salida a un múltiplo P/FCF."""
    if not revenue0 or not shares or fcf_margin is None:
        return None
    fcfs = [revenue0 * (1 + growth) ** t * fcf_margin for t in range(1, years + 1)]
    pv = sum(f / (1 + rate) ** t for t, f in enumerate(fcfs, 1))
    tv = max(fcfs[-1], 0) * exit_multiple
    return (pv + tv / (1 + rate) ** years - (net_debt or 0)) / shares


def historical_multiples(df, prices, shares_now=None):
    """Múltiplos al cierre de cada ejercicio (precio de ese día / dato del año)."""
    rows = []
    for col in [c for c in df.columns if c != "Últ. 12 m"]:
        date = pd.Timestamp(f"{col}-12-31")
        px = prices[prices.index <= date]
        if px.empty:
            continue
        p = float(px.iloc[-1])
        sh = df.at["_acciones", col] if "_acciones" in df.index and pd.notna(df.at["_acciones", col]) else shares_now
        eps, fcf, ebitda, nd, eq = (df.at[k, col] for k in ("bpa", "fcf", "ebitda", "deuda_neta", "_patrimonio"))
        rows.append({
            "Año": col,
            "PER": p / eps if eps and eps > 0 else np.nan,
            "P/FCF": p * sh / fcf if sh and fcf and fcf > 0 else np.nan,
            "EV/EBITDA": (p * sh + nd) / ebitda if sh and ebitda and ebitda > 0 and pd.notna(nd) else np.nan,
            "P/VC": p * sh / eq if sh and eq and eq > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def multiples_value(hist, eps, fcf_ps, ebitda, net_debt, shares, book_ps, financial=False):
    """Valor por acción aplicando la mediana histórica de cada múltiplo al dato actual."""
    med = hist.median(numeric_only=True) if not hist.empty else pd.Series(dtype=float)
    vals = {}
    if pd.notna(med.get("PER")) and eps and eps > 0:
        vals["PER"] = med["PER"] * eps
    if financial:
        if pd.notna(med.get("P/VC")) and book_ps and book_ps > 0:
            vals["P/VC"] = med["P/VC"] * book_ps
    else:
        if pd.notna(med.get("P/FCF")) and fcf_ps and fcf_ps > 0:
            vals["P/FCF"] = med["P/FCF"] * fcf_ps
        if pd.notna(med.get("EV/EBITDA")) and ebitda and ebitda > 0 and shares and net_debt is not None:
            vals["EV/EBITDA"] = (med["EV/EBITDA"] * ebitda - net_debt) / shares
    vals = {k: v for k, v in vals.items() if v > 0}
    return (float(np.mean(list(vals.values()))) if vals else None), vals


def fair_value(dcf_value, mult_value):
    """Media ponderada 50/50 de DCF y múltiplos; si falta uno, se usa el otro."""
    vals = [v for v in (dcf_value, mult_value) if v and v > 0]
    return float(np.mean(vals)) if vals else None


def valuation_verdict(price, fair, band=0.15):
    if not fair:
        return "SIN VALORACIÓN", None, None
    margin, upside = 1 - price / fair, fair / price - 1
    if price < fair * (1 - band):
        return "INFRAVALORADA", margin, upside
    if price > fair * (1 + band):
        return "SOBREVALORADA", margin, upside
    return "CORRECTAMENTE VALORADA", margin, upside


def default_growth(df):
    """Crecimiento por defecto del DCF: histórico de ventas acotado entre -5 % y 15 %."""
    annual = df[[c for c in df.columns if c != "Últ. 12 m"]]
    g = cagr(annual.loc["ingresos"])
    return min(max(g if g is not None else 0.03, -0.05), 0.15)


def estimate_value(df, p, price, shares, beta, rf, fx, financial, g=None, erp=ERP):
    """Valor razonable por acción en moneda de cotización. p: precios de cotización; fx: cuentas -> cotización.
    Devuelve dict con fair, verdict, margin, upside, rate, g, dcf, mult, parts (en cotización) y hist."""
    g = default_growth(df) if g is None else g
    fxd = fx or 1
    nd = latest(df, "deuda_neta")
    rate = wacc(rf, beta, price / fxd * (shares or 0), latest(df, "_deuda"), latest(df, "_intereses"),
                latest(df, "_impuesto") or 0.21, erp)
    dcf_ps = None if financial else dcf(latest(df, "fcf"), g, rate, nd, shares)
    hist = historical_multiples(df, p / fxd, shares)
    eq, fcf_l = latest(df, "_patrimonio"), latest(df, "fcf")
    mult_ps, parts = multiples_value(hist, latest(df, "bpa"), fcf_l / shares if fcf_l and shares else None,
                                     latest(df, "ebitda"), nd, shares, eq / shares if eq and shares else None, financial)
    conv = lambda x: x * fx if x and fx else None
    fair = fair_value(conv(dcf_ps), conv(mult_ps)) if fx else None
    verdict, margin, upside = valuation_verdict(price, fair)
    return {"fair": fair, "verdict": verdict, "margin": margin, "upside": upside, "rate": rate, "g": g,
            "dcf": conv(dcf_ps), "mult": conv(mult_ps), "parts": {k: conv(x) for k, x in parts.items()}, "hist": hist}


ACTIONS = ["COMPRAR MÁS", "MANTENER", "REDUCIR", "VENDER"]


def recommend(is_stock, price, sma200, weight, cap, verdict=None, gp_pct=None, risk_ok=True, r_3m=None):
    """Qué hacer con una posición: (acción de ACTIONS, motivos). Reglas explícitas, sin caja negra.
    weight = peso en todo tu patrimonio invertido; cap = tope por posición de tu perfil."""
    why = []
    up = sma200 is not None and price > sma200
    if not is_stock:  # fondos y ETF: aportar o mantener; no se valoran por resultados
        if weight > 0.40:
            return "MANTENER", [f"Pesa el {weight:.0%} de todo tu dinero invertido: no aportes más aquí".replace(".", ",")]
        if sma200 is not None and not up and (r_3m or 0) < 0:
            return "MANTENER", ["En caída (bajo su media de 200 sesiones)",
                                "En fondos a largo plazo no se vende por una caída: si aportas cada mes, compras más barato"]
        return "COMPRAR MÁS", ["Tendencia sana" if up else "Sin tendencia clara",
                               "Fondo diversificado: aportar periódicamente es la estrategia más eficaz"]
    pts = 0
    if verdict == "INFRAVALORADA":
        pts += 2; why.append("Barata según el modelo de valoración")
    elif verdict == "SOBREVALORADA":
        pts -= 2; why.append("Cara según el modelo de valoración")
    elif verdict == "CORRECTAMENTE VALORADA":
        why.append("Precio razonable según el modelo")
    if sma200 is not None:
        pts += 1 if up else -1
        why.append("Tendencia alcista (sobre su media de 200 sesiones)" if up else "Tendencia bajista (bajo su media de 200 sesiones)")
    if not risk_ok:
        pts -= 1; why.append("Más riesgo del adecuado para tu perfil")
    if gp_pct is not None and gp_pct < -0.5 and not up:
        pts -= 1; why.append(f"Pierdes un {-gp_pct:.0%} y sigue cayendo: revisa si la idea sigue en pie".replace(".", ","))
    if weight > 1.5 * cap:
        why.append(f"Pesa el {weight:.1%} de tu patrimonio, por encima del tope del {cap:.0%}".replace(".", ","))
        return ("VENDER" if pts <= -3 else "REDUCIR"), why
    if pts >= 2:
        if weight < cap:
            return "COMPRAR MÁS", why
        why.append("Ya está en el tope de peso para tu perfil")
        return "MANTENER", why
    if pts <= -3:
        return "VENDER", why
    if pts <= -2:
        return "REDUCIR", why
    return "MANTENER", why


def entry_plan(price, fair, supports, sma200=None, band=0.15):
    """Entrada escalonada en 3 tramos (40/30/30) sobre soportes técnicos y valor razonable.

    Devuelve (tramos [(precio, peso, motivo)], nivel de invalidación).
    """
    # soportes a más de un 35 % de distancia no son zonas de entrada realistas
    levels = {round(s, 4): "Soporte (mínimo anterior)" for s in supports if s and price * 0.65 <= s < price}
    if sma200 and price * 0.65 <= sma200 < price:
        levels[round(sma200, 4)] = "Media de 200 sesiones"
    if fair and price * 0.65 <= fair * (1 - band) < price:
        levels[round(fair * (1 - band), 4)] = "Valor razonable con 15 % de margen"
    below = sorted(levels.items(), reverse=True)
    first = (price, "Precio actual (ya cotiza con margen)") if fair and price <= fair * (1 - band) else None
    picks = ([first] if first else []) + below
    while len(picks) < 3:
        base = picks[-1][0] if picks else price
        picks.append((base * 0.93, "Caída adicional del 7 %"))
    tramos = [(p, w, why) for (p, why), w in zip(picks[:3], (0.4, 0.3, 0.3))]
    return tramos, tramos[-1][0] * 0.90


def position_size(profile, vol, portfolio_value=None, max_corr=None):
    """Peso sugerido: tope del perfil, reducido si la acción es más volátil que TARGET_VOL o muy correlada."""
    w = PROFILE_CAP[profile] * (min(1.0, TARGET_VOL / vol) if vol else 1.0)
    if max_corr is not None and max_corr > 0.8:
        w /= 2
    return w, (w * portfolio_value if portfolio_value else None)


def _es(s):
    """Número ya formateado a estilo español (sin miles): 0.5 -> 0,5."""
    return s.replace(".", ",")


def portfolio_fit(returns, weights, sectors, new_t, new_sector, new_weight, risk_ok):
    """Encaje de una nueva posición. returns: DataFrame de rentabilidades (cartera + nueva).

    Devuelve dict con correlaciones, concentración sectorial, volatilidad antes/después, veredicto y motivos.
    """
    held = [t for t in weights if t in returns.columns and t != new_t]
    corr = returns.corr()[new_t].drop(new_t, errors="ignore").reindex(held) if held else pd.Series(dtype=float)
    w_before = pd.Series(weights).reindex(held).fillna(0)
    w_before = w_before / w_before.sum() if w_before.sum() else w_before
    w_after = pd.concat([w_before * (1 - new_weight), pd.Series({new_t: new_weight})])
    w_after = w_after.groupby(level=0).sum()
    vol = lambda w: float(np.sqrt(w @ returns[w.index].cov() @ w) * np.sqrt(252)) if len(w) else None
    vb, va = vol(w_before) if held else None, vol(w_after)
    sec = pd.Series({t: (new_sector if t == new_t else sectors.get(t)) or "Otros" for t in w_after.index})
    sector_after = float(w_after[sec == (new_sector or "Otros")].sum())

    reasons, level = [], 0
    if not risk_ok:
        reasons.append("Su riesgo supera lo adecuado para tu perfil"); level = 2
    if sector_after > 0.30:
        reasons.append(f"Tu peso en su sector subiría al {_es(f"{sector_after:.0%}")} (> 30 %)"); level = 2
    elif sector_after > 0.20:
        reasons.append(f"Tu peso en su sector subiría al {_es(f"{sector_after:.0%}")}"); level = max(level, 1)
    if not corr.empty and corr.max() > 0.8:
        reasons.append(f"Se mueve casi igual que {corr.idxmax()} (correlación {_es(f"{corr.max():.2f}")})"); level = max(level, 1)
    if vb and va and va > vb * 1.10:
        reasons.append(f"Sube la volatilidad de tu cartera del {_es(f"{vb:.1%}")} al {_es(f"{va:.1%}")}"); level = max(level, 1)
    if vb and va and va < vb:
        reasons.append(f"Baja la volatilidad de tu cartera del {_es(f"{vb:.1%}")} al {_es(f"{va:.1%}")} (diversifica)")
    if not corr.empty and corr.max() < 0.5:
        reasons.append("Poca correlación con lo que ya tienes: aporta diversificación")
    return {"correlaciones": corr, "sector_despues": sector_after, "vol_antes": vb, "vol_despues": va,
            "veredicto": ["ENCAJA", "ENCAJA CON MATICES", "NO ENCAJA"][level], "motivos": reasons}


# ---------------- Análisis adicionales ----------------

def macd(p, fast=12, slow=26, signal=9):
    line = p.ewm(span=fast, adjust=False).mean() - p.ewm(span=slow, adjust=False).mean()
    return line, line.ewm(span=signal, adjust=False).mean()


def altman_z(df, market_cap):
    """Altman Z (empresas industriales). > 2,99 zona segura, < 1,81 riesgo de quiebra."""
    col = [c for c in df.columns if c != "Últ. 12 m"][-1]
    g = lambda k: df.at[k, col] if k in df.index and pd.notna(df.at[k, col]) else None
    ta, tl, wc, re_, ebit, rev = g("_activo"), g("_pasivo"), g("_fondo_maniobra"), g("_reservas"), g("ebit"), g("ingresos")
    if not all(v is not None for v in (ta, tl, wc, re_, ebit, rev)) or not ta or not tl or not market_cap:
        return None
    return 1.2 * wc / ta + 1.4 * re_ / ta + 3.3 * ebit / ta + 0.6 * market_cap / tl + 1.0 * rev / ta


def sensitivity(stock, factor, is_rate=False):
    """Beta semanal de la acción frente a un factor macro. Para tipos: % de movimiento por +1 punto de rentabilidad."""
    s = stock.resample("W").last().pct_change()
    f = factor.resample("W").last()
    f = f.diff() if is_rate else f.pct_change()
    both = pd.concat([s, f], axis=1, join="inner").dropna()
    if len(both) < 30 or both.iloc[:, 1].var() == 0:
        return None, None
    return float(both.cov().iloc[0, 1] / both.iloc[:, 1].var()), float(both.corr().iloc[0, 1])


SECTOR_CYCLE = {
    "Technology": "Cíclico de crecimiento: sensible a tipos de interés (descuenta beneficios lejanos) y al gasto empresarial.",
    "Healthcare": "Defensivo: demanda estable; riesgo regulatorio y de patentes.",
    "Financial Services": "Cíclico: los bancos ganan con tipos altos y curva empinada; sufren en recesión por la morosidad.",
    "Consumer Cyclical": "Cíclico: depende del consumo, el empleo y la confianza del consumidor.",
    "Consumer Defensive": "Defensivo: consumo básico, aguanta mejor las recesiones; sensible a costes de materias primas.",
    "Industrials": "Cíclico: ligado al PIB, la inversión y el comercio mundial.",
    "Energy": "Cíclico: depende sobre todo del precio del petróleo y del gas.",
    "Utilities": "Defensivo: muy sensible a los tipos de interés (se comporta como un bono).",
    "Real Estate": "Sensible a tipos de interés y al crédito.",
    "Basic Materials": "Cíclico: depende de la demanda industrial y de China.",
    "Communication Services": "Mixto: publicidad cíclica, telecomunicaciones defensivas.",
}
