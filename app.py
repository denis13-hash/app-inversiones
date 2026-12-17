"""Analizador de inversiones. Ejecutar: streamlit run app.py"""
import hmac
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import analysis as an
import brokers
import stock_search as ss
import valuation as v

st.set_page_config(page_title="Analizador de inversiones", page_icon="📈", layout="wide")

# En la nube la app es pública: si hay APP_PASSWORD en los Secrets, pide contraseña antes de enseñar nada.
_password = os.environ.get("APP_PASSWORD")
if _password and not st.session_state.get("entrada_ok"):
    st.title("📈 Analizador de inversiones")
    if hmac.compare_digest(st.text_input("Contraseña", type="password"), _password):
        st.session_state["entrada_ok"] = True
        st.rerun()
    st.stop()
# Streamlit no traduce el cargador de archivos: se sustituyen sus textos en inglés por CSS.
st.markdown("""<style>
[data-testid="stFileUploaderDropzoneInstructions"] span, [data-testid="stFileUploaderDropzoneInstructions"] small {display:none}
[data-testid="stFileUploaderDropzoneInstructions"] > div::after {content:"Arrastra aquí tu archivo CSV"}
[data-testid="stFileUploaderDropzone"] button {font-size:0}
[data-testid="stPopover"] button p {font-size:1.8rem; line-height:1}
[data-testid="stPopover"] button [data-testid="stIconMaterial"] {display:none}
[class*="st-key-boton-analizar"] button {min-height:4rem}
[class*="st-key-boton-analizar"] button p {font-size:1.4rem; font-weight:700}
[data-testid="stFileUploaderDropzone"] button::after {content:"Buscar archivo"; font-size:0.9rem}
</style>""", unsafe_allow_html=True)

TABS = {
    "Acciones": "AAPL, MSFT, NVDA, SAN.MC, ITX.MC, ASML.AS",
    "ETF y fondos": "SPY, QQQ, IWDA.AS, VWCE.DE, AGG, GLD",
    "Cripto": "BTC-USD, ETH-USD, SOL-USD",
    "Divisas": "EURUSD=X, GBPUSD=X, USDJPY=X",
    "Materias primas": "GC=F, CL=F, SI=F",
}
PCT = ["r_1m", "r_3m", "r_6m", "r_1a", "cagr_3a", "cagr_5a", "volatilidad", "max_dd", "var95"]
LABELS = {
    "precio": "Precio", "r_1m": "1 mes", "r_3m": "3 meses", "r_6m": "6 meses", "r_1a": "1 año",
    "cagr_3a": "CAGR 3a", "cagr_5a": "CAGR 5a", "volatilidad": "Volatilidad", "sharpe": "Sharpe",
    "sortino": "Sortino", "max_dd": "Caída máx.", "var95": "VaR 95% diario", "beta": "Beta", "rsi": "RSI",
}


@st.cache_data(ttl=3600, show_spinner=False)
def prices(ticker):
    s = yf.Ticker(ticker).history(period="5y", auto_adjust=True)["Close"]
    s.index = s.index.tz_localize(None).normalize()
    return s


@st.cache_data(ttl=86400, show_spinner=False)
def fundamentals(ticker):
    try:
        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}


QUOTE_TYPES = {"EQUITY": "Acciones", "ETF": "ETF y fondos", "MUTUALFUND": "ETF y fondos",
               "CRYPTOCURRENCY": "Cripto", "CURRENCY": "Divisas", "FUTURE": "Materias primas"}


# Bolsas secundarias/poco líquidas: Yahoo a veces las pone primero (p. ej. ZARA.NE para Inditex).
MINOR_EXCHANGES = {"NEO", "TLO", "HAM", "HAN", "MUN", "DUS", "STU", "BER", "MEX", "PNK", "OQB", "OQX", "VIE", "CXE"}


def looks_like_ticker(q):
    return " " not in q and (q.isupper() or any(ch in q for ch in ".-=^"))


@st.cache_data(ttl=3600, show_spinner=False)
def search_tickers(q):
    try:
        found = [x for x in yf.Search(q, max_results=10).quotes if x.get("symbol")]
    except Exception:
        found = []
    found.sort(key=lambda x: x.get("exchange") in MINOR_EXCHANGES)  # estable: mantiene el orden de Yahoo
    if looks_like_ticker(q) and q.upper() not in {x["symbol"] for x in found}:
        found.insert(0, {"symbol": q.upper(), "shortname": "ticker exacto"})  # p. ej. ITX.MC
    return found


@st.cache_data(ttl=1800, show_spinner=False)
def news(query):
    try:
        return ss.spanish_news(query)
    except Exception:
        return []


@st.cache_data(ttl=21600, show_spinner=False)
def earnings(ticker):
    t = yf.Ticker(ticker)
    try:
        cal = t.calendar or {}
    except Exception:
        cal = {}
    try:
        past = t.earnings_dates
    except Exception:
        past = None
    return cal, past


@st.cache_data(ttl=86400, show_spinner=False)
def statements(ticker):
    t = yf.Ticker(ticker)
    attrs = {"is": "income_stmt", "bs": "balance_sheet", "cf": "cashflow", "qis": "quarterly_income_stmt",
             "qcf": "quarterly_cashflow", "div": "dividends"}
    out = {}
    for k, attr in attrs.items():
        try:
            out[k] = getattr(t, attr)
        except Exception:
            out[k] = pd.Series(dtype=float) if k == "div" else pd.DataFrame()
    return out


def fx_rate(src, dst):
    """Tipo de cambio para pasar cifras de las cuentas (src) a la moneda de cotización (dst)."""
    if not src or not dst or src == dst:
        return 1.0
    if dst == "GBp":  # Londres cotiza en peniques
        r = fx_rate(src, "GBP")
        return r * 100 if r else None
    try:
        return float(prices(f"{src}{dst}=X").iloc[-1])
    except Exception:
        return None


def analyze(ticker, tipo, horizon, bench):
    p = prices(ticker)
    if len(p) < 60:
        raise ValueError("sin datos suficientes (¿ticker correcto?)")
    m = an.metrics(p, prices(bench) if bench else None, 365 if tipo == "Cripto" else 252)
    fund = fundamentals(ticker) if tipo == "Acciones" and horizon == "largo" else None
    score, why = an.score_horizon(m, horizon, fund)
    return p, m, an.risk_level(m), score, why


def fmt(k, v):
    if v is None or pd.isna(v):
        return "—"
    return pct(v) if k in PCT else num(v)


def es(s):
    """Formato numérico español: 1,234.5 -> 1.234,5"""
    return s.translate(str.maketrans(",.", ".,"))


def num(v, d=2):
    return es(f"{v:,.{d}f}")


def pct(v, d=1, sign=False):
    return es(f"{v:{'+' if sign else ''}.{d}%}")


def fecha(s):
    return pd.to_datetime(s).strftime("%d/%m/%Y")


def fmt_kind(kind, val):
    """Formatea según el tipo de métrica de valuation.METRICS."""
    if val is None or pd.isna(val):
        return "—"
    return {"m": lambda: num(val / 1e6, 0), "p": lambda: pct(val), "n": lambda: num(val), "x": lambda: num(val) + "x"}[kind]()


def price_chart(p, ticker):
    fig = go.Figure(go.Scatter(x=p.index, y=p, name=ticker))
    for n in (50, 200):
        fig.add_scatter(x=p.index, y=p.rolling(n).mean(), name=f"Media {n}", line={"dash": "dot"})
    fig.update_layout(height=380, margin={"t": 30, "b": 10}, legend={"orientation": "h"}, separators=",.",
                      xaxis={"tickformat": "%m/%Y", "hoverformat": "%d/%m/%Y"})  # sin nombres de mes en inglés
    return fig


# --- Barra lateral: perfil del inversor ---
st.sidebar.header("Tu perfil")
horizon_label = st.sidebar.radio("Horizonte de inversión", list(an.HORIZONS))
horizon = an.HORIZONS[horizon_label]
profile = st.sidebar.select_slider("Tolerancia al riesgo", list(an.PROFILE_MAX_RISK), value="Moderado")
bench = st.sidebar.text_input("Índice de referencia (para beta)", "SPY").strip().upper()
st.sidebar.caption(
    "Herramienta informativa basada en datos históricos. No es asesoramiento financiero: "
    "rentabilidades pasadas no garantizan rentabilidades futuras."
)

menu_slot, title_slot = st.columns([1, 4], vertical_alignment="center")  # ☰ menú arriba a la izquierda
title_slot.markdown("## 📈 Analizador de inversiones")
st.caption(f"Análisis para **{horizon_label.lower()}** · perfil **{profile.lower()}**")


def render_detail(ticker, p, m, risk, score, why, chart=True):
    c = st.columns(4)
    c[0].metric("Precio", fmt("precio", m["precio"]), fmt("r_1m", m["r_1m"]) + " (1 mes)")
    c[1].metric("Riesgo", an.RISK_LEVELS[risk - 1], f"{risk}/5", delta_color="off")
    c[2].metric(f"Puntuación {horizon}", f"{score}/100", an.verdict(score), delta_color="off")
    fits = risk <= an.PROFILE_MAX_RISK[profile]
    c[3].metric("¿Encaja con tu perfil?", "Sí" if fits else "No")
    if not fits:
        st.warning(f"Riesgo {an.RISK_LEVELS[risk - 1].lower()} por encima de lo adecuado para un perfil {profile.lower()}.")

    left, right = st.columns([2, 1]) if chart else (None, st.container())
    if chart:
        left.plotly_chart(price_chart(p, ticker), width="stretch")
    with right:
        st.subheader("Por qué esta puntuación")
        for text, pts in sorted(why, key=lambda x: -x[1]):
            st.markdown(f"{'🟢' if pts > 0 else '🔴'} {text} ({pts:+d})")
        if not why:
            st.write("Sin señales suficientes.")
    st.dataframe(
        pd.DataFrame([{LABELS[k]: fmt(k, m[k]) for k in LABELS}]), hide_index=True, width="stretch"
    )


def analyze_button(t, tipo, name, info, p, m, risk, place, label="📊 ANALIZAR", show=True):
    """Botón grande que abre/cierra el análisis completo. Devuelve si está abierto.
    Solo un análisis abierto a la vez en toda la app: sus widgets usan claves por ticker y chocarían."""
    open_ = st.session_state.get("analizar") == (place, t)
    if st.button("✖ Cerrar análisis" if open_ else label, key=f"boton-analizar-{place}",
                 type="secondary" if open_ else "primary", width="stretch"):
        st.session_state["analizar"] = None if open_ else (place, t)
        st.rerun()
    if open_ and show:
        with st.container(border=True):
            render_analysis(t, tipo, name, info, p, m, risk)
    return open_


def asset_tab(tipo, default):
    tickers = [t.strip().upper() for t in st.text_input("Tickers (separados por coma)", default, key=tipo).split(",") if t.strip()]
    rows, results = [], {}
    for t in tickers:
        try:
            res = analyze(t, tipo, horizon, bench)
        except Exception as e:
            st.error(f"{t}: {e}")
            continue
        results[t] = res
        _, m, risk, score, _ = res
        rows.append({
            "Ticker": t, "Precio": fmt("precio", m["precio"]), "1 año": fmt("r_1a", m["r_1a"]),
            "Volatilidad": fmt("volatilidad", m["volatilidad"]), "Caída máx.": fmt("max_dd", m["max_dd"]),
            "Sharpe": fmt("sharpe", m["sharpe"]), "Riesgo": f"{risk} · {an.RISK_LEVELS[risk - 1]}",
            "Puntuación": score, "Veredicto": an.verdict(score),
            "Perfil": "✅" if risk <= an.PROFILE_MAX_RISK[profile] else "⚠️",
        })
    if not rows:
        return
    st.dataframe(
        pd.DataFrame(rows).sort_values("Puntuación", ascending=False), hide_index=True, width="stretch",
        column_config={"Puntuación": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d")},
    )
    pick = st.selectbox("Ver detalle", list(results), key=f"pick-{tipo}")
    p, m, risk, _, _ = results[pick]
    info = fundamentals(pick)
    analyze_button(pick, tipo, info.get("longName") or info.get("shortName") or pick, info, p, m, risk, tipo)
    render_detail(pick, *results[pick])


def to_base(ccy, base):
    """Multiplicador para pasar importes en `ccy` (moneda de cotización) a la moneda base."""
    if ccy == "GBp":  # Londres cotiza en peniques
        r = fx_rate("GBP", base)
        return r / 100 if r else None
    return fx_rate(ccy, base)


def value_positions(pos, base_ccy):
    """Valora las posiciones en la moneda base. Devuelve (df o None, cierres, cambios, errores)."""
    rows, closes, fxs, errors = [], {}, {}, []
    for _, r in pos.iterrows():
        t = r["Ticker"]
        try:
            p, m, risk, score, _ = analyze(t, r["Tipo"], horizon, bench)
        except Exception as e:
            errors.append(f"{t}: {e}")
            continue
        info = fundamentals(t)
        ccy = info.get("currency")
        fx = to_base(ccy, base_ccy)
        if fx is None:
            errors.append(f"{t}: no se pudo obtener el cambio {ccy}/{base_ccy}.")
            continue
        buy_ccy = r.get("Moneda compra") if isinstance(r.get("Moneda compra"), str) and r.get("Moneda compra") else ccy
        buy_fx = fx if buy_ccy == ccy else to_base(buy_ccy, base_ccy)
        if buy_fx is None:
            errors.append(f"{t}: no se pudo obtener el cambio {buy_ccy}/{base_ccy}.")
            continue
        closes[t], fxs[t] = p, fx
        buy = r["Precio compra"]
        rows.append({"Cartera": r.get("Cartera") or brokers.DEFAULT_PORTFOLIO,
                     "Ticker": t, "Nombre": info.get("shortName") or t, "Tipo": r["Tipo"], "Moneda": ccy,
                     "Cantidad": r["Cantidad"], "Precio compra": buy, "Moneda compra": buy_ccy, "Precio actual": m["precio"],
                     "Valor": m["precio"] * r["Cantidad"] * fx,
                     "Coste": buy * r["Cantidad"] * buy_fx if pd.notna(buy) and buy > 0 else float("nan"),
                     "Hoy %": p.iloc[-1] / p.iloc[-2] - 1 if len(p) > 1 else None,
                     "1 sem %": an._ret(p, 7), "1 mes %": m["r_1m"],
                     "_sma200": m["sma200"], "_r3m": m["r_3m"], "_vol": m["volatilidad"],
                     "_riesgo_ok": risk <= an.PROFILE_MAX_RISK[profile],
                     "_especulativa": r["Tipo"] == "Acciones" and is_speculative(info),
                     "Riesgo": f"{risk} · {an.RISK_LEVELS[risk - 1]}", "Veredicto": an.verdict(score),
                     "Sector": (ss.SECTORS.get(info.get("sector")) or "Otros") if r["Tipo"] == "Acciones" else r["Tipo"]})
    if not rows:
        return None, closes, fxs, errors
    df = pd.DataFrame(rows)
    df["Peso"] = df["Valor"] / df["Valor"].sum()
    df["G/P"] = df["Valor"] - df["Coste"]
    df["G/P %"] = df["G/P"] / df["Coste"]
    df["Hoy"] = df["Valor"] - df["Valor"] / (1 + df["Hoy %"].astype(float))
    return df, closes, fxs, errors


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def stock_valuation(t):
    """Veredicto de valoración con los supuestos por defecto (el mismo modelo que 📊 Analizar). None si no se puede."""
    try:
        info, stm, p = fundamentals(t), statements(t), prices(t)
        if stm is None or stm["is"].empty:
            return None
        df = v.fundamentals(stm["is"], stm["bs"], stm["cf"], stm["qis"], stm["qcf"])
        fin_ccy, ccy = info.get("financialCurrency") or info.get("currency"), info.get("currency")
        rf = float(prices("^TNX").iloc[-1]) / 100
        val = v.estimate_value(df, p, float(p.iloc[-1]), info.get("sharesOutstanding"), float(info.get("beta") or 1.0),
                               rf, fx_rate(fin_ccy, ccy), info.get("sector") == "Financial Services")
        return val["verdict"] if val["fair"] else None
    except Exception:
        return None


def add_recommendations(df, total_all):
    """Columna Recomendación + motivos. Pesos sobre TODO el patrimonio (las 3 carteras)."""
    cap = v.PROFILE_CAP[profile]
    w_all = df.groupby("Ticker")["Valor"].sum() / total_all
    recs = []
    for _, r in df.iterrows():
        stock = r["Tipo"] == "Acciones"
        recs.append(v.recommend(stock, r["Precio actual"], r["_sma200"], float(w_all[r["Ticker"]]), cap,
                                stock_valuation(r["Ticker"]) if stock else None,
                                None if pd.isna(r["G/P %"]) else r["G/P %"], r["_riesgo_ok"], r["_r3m"]))
    return df.assign(**{"Qué hacer": [a for a, _ in recs], "Motivos": [" · ".join(w) for _, w in recs]})


def is_speculative(info):
    """Pequeña (< 2.000 M) o en pérdidas: apuesta especulativa."""
    mcap, margin = info.get("marketCap"), info.get("profitMargins")
    return bool((mcap and mcap < 2e9) or (margin is not None and margin < 0))


def investor_style(df):
    """Tu forma de invertir, deducida de tus posiciones (todas las carteras)."""
    total = df["Valor"].sum()
    stocks = df[df["Tipo"] == "Acciones"]
    spec = stocks[stocks["_especulativa"]]
    funds = df[df["Tipo"] != "Acciones"]
    us_idx = funds[funds["Nombre"].str.contains(r"500|U\.?S\.? |US Index|S&P", case=False, regex=True)]
    return {"posicion_tipica": float(stocks.groupby("Ticker")["Valor"].sum().median()) if not stocks.empty else None,
            "peso_fondos": funds["Valor"].sum() / total,
            "peso_especulativas": spec["Valor"].sum() / total,
            "gp_especulativas": spec["G/P"].sum(min_count=1) / spec["Coste"].sum(min_count=1) if not spec.empty else None,
            "n_especulativas": spec["Ticker"].nunique(),
            "peso_indice_eeuu": us_idx["Valor"].sum() / total,
            "peso_tecnologia": stocks.loc[stocks["Sector"] == ss.SECTORS.get("Technology"), "Valor"].sum() / total}


def set_cartera_state(df):
    st.session_state["cartera"] = {"pesos": df.groupby("Ticker")["Peso"].sum().to_dict(),
                                   "sectores": dict(zip(df["Ticker"], df["Sector"])), "total": df["Valor"].sum(),
                                   "estilo": investor_style(df)}


def ensure_cartera_state():
    """Carga la cartera guardada para 📊 Analizar aunque no se haya abierto la sección Mi cartera."""
    if "cartera" in st.session_state:
        return
    try:
        pos = brokers.load_positions()
    except Exception:
        return
    pos = pos.dropna(subset=["Ticker", "Cantidad"])
    pos = pos[pos["Cantidad"] > 0]
    if not pos.empty:
        df = value_positions(pos, st.session_state.get("base_ccy", "EUR"))[0]
        if df is not None:
            set_cartera_state(df)


def portfolio_tab():
    st.info("**Cómo se usa:** ① añade una fila por cada compra (cartera, ticker, tipo, cantidad y precio medio de compra "
            "con su moneda) → ② pulsa **💾 Guardar cartera**. Queda guardada para la próxima vez y el "
            "botón 📊 Analizar la usa para decirte si una acción encaja y cuánto comprar.")
    if "cartera_base" not in st.session_state:
        try:
            st.session_state["cartera_base"] = brokers.load_positions()
        except Exception as e:  # archivo dañado: no se borra, se avisa
            st.error(f"No se pudo leer {brokers.PORTFOLIO_FILE.name}: {e}")
            st.session_state["cartera_base"] = brokers.empty_positions()
    saved = st.session_state["cartera_base"]

    with st.expander("📥 Importar / 📤 exportar CSV"):
        st.caption("Columnas: " + ", ".join(brokers.POSITION_COLUMNS) + ". Importar reemplaza tu cartera guardada por la del archivo.")
        up = st.file_uploader("CSV de posiciones", type="csv")
        if up is not None and st.button("Importar este CSV"):
            try:
                n = brokers.save_positions(brokers.from_csv(up))  # se guarda ya: tras importar no hay cambios que activen Guardar
                st.session_state["cartera_base"] = brokers.load_positions()
                st.toast(f"Cartera importada y guardada ({n} posiciones)")
                st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1
                st.rerun()
            except ValueError as e:
                st.error(str(e))
        st.download_button("Descargar mi cartera (CSV)", saved.to_csv(index=False).encode("utf-8"),
                           "cartera.csv", "text/csv", disabled=saved.empty)

    base_ccy = st.radio("Moneda de la cartera", ["EUR", "USD"], horizontal=True, key="base_ccy")
    editor_box = st.expander("✏️ Editar posiciones a mano (para comprar o vender usa 🛒 Compra y venta)",
                             expanded=saved.empty)
    edited = editor_box.data_editor(
        saved, num_rows="dynamic", width="stretch", hide_index=True, key=f"editor-{st.session_state.get('editor_v', 0)}",
        column_config={
            "Ticker": st.column_config.TextColumn(required=True, help="Código de Yahoo. Si no lo sabes, búscalo en 🔎 Buscador (ej.: ITX.MC, AAPL, BTC-USD)."),
            "Tipo": st.column_config.SelectboxColumn(options=brokers.ASSET_TYPES, default="Acciones", required=True),
            "Cantidad": st.column_config.NumberColumn(min_value=0.0, required=True, help="Número de acciones, participaciones o monedas."),
            "Precio compra": st.column_config.NumberColumn(min_value=0.0, help="Precio medio al que compraste (coste medio / BEP)."),
            "Moneda compra": st.column_config.SelectboxColumn(options=["EUR", "USD", "GBP", "CHF"],
                                                              help="Moneda del precio de compra. Vacío = la moneda en que cotiza."),
            "Cartera": st.column_config.TextColumn(default=brokers.DEFAULT_PORTFOLIO,
                                                   help="Nombre de la cartera o bróker. Sirve para verlas por separado."),
        },
    )
    tk = edited["Ticker"].astype(str).str.strip().str.upper()
    edited = edited.assign(Ticker=tk.where(~tk.isin(["NONE", "NAN", ""])))
    dirty = not edited.reset_index(drop=True).equals(saved.reset_index(drop=True))
    c1, c2 = editor_box.columns([1, 3])
    if c1.button("💾 Guardar cartera", type="primary", disabled=not dirty, width="stretch"):
        n = brokers.save_positions(edited)
        st.session_state["cartera_base"] = brokers.load_positions()
        st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1
        st.toast(f"Cartera guardada ({n} posiciones)")
        st.rerun()
    c2.caption("⚠️ Tienes cambios sin guardar." if dirty else f"✅ Guardada en {brokers.PORTFOLIO_FILE.name}.")
    if dirty:
        st.warning("Tienes cambios sin guardar en la tabla de posiciones.")

    pos = edited.dropna(subset=["Ticker", "Cantidad"])
    pos = pos[pos["Cantidad"] > 0]
    if pos.empty:
        st.session_state.pop("cartera", None)
        st.write("Tu cartera está vacía. Añade tu primera posición en la tabla de arriba.")
        return

    df, closes, fxs, errors = value_positions(pos, base_ccy)
    for e in errors:
        st.error(e)
    if df is None:
        return
    # el análisis (📊 Analizar) usa la cartera guardada completa (todas), no ediciones a medias
    if not dirty:
        set_cartera_state(df)
    with st.spinner("Calculando qué hacer con cada posición (la primera vez tarda un poco)..."):
        df = add_recommendations(df, df["Valor"].sum())
    names = sorted(df["Cartera"].unique())
    tabs = st.tabs(["🌐 Todas"] + [f"📁 {n}" for n in names]) if len(names) > 1 else [st.container()]
    for tab, name in zip(tabs, ["Todas"] + names):
        with tab:
            dfv = df if name == "Todas" else df[df["Cartera"] == name].copy()
            dfv["Peso"] = dfv["Valor"] / dfv["Valor"].sum()
            render_portfolio_view(dfv, {t: closes[t] for t in dfv["Ticker"].unique()}, fxs, base_ccy, name,
                                  show_cartera=name == "Todas" and len(names) > 1)


def pos_label(t, qty):
    return f"{t} · {num(qty, 4)} títulos"


def go_trade(op, cartera, t, qty):
    """Lleva a 🛒 Compra y venta con la operación ya rellenada (se llama desde un botón, antes de pintar)."""
    st.session_state["seccion"] = "🛒 Compra y venta"
    st.session_state["op_tipo"] = op
    if op == "🟢 Comprar":
        st.session_state.update(op_cartera=cartera, op_q=t)
    else:
        st.session_state.update(op_cartera_v=cartera, op_pos_v=pos_label(t, qty))


def position_actions(r, key):
    """Panel de la posición elegida en la tabla: analizar, comprar más o vender."""
    t, tipo = r["Ticker"], r["Tipo"]
    with st.container(border=True):
        st.markdown(f"**{r['Nombre']}** ({t}) · {r['Cartera']} · {ACTION_ICONS[r['Qué hacer']]} {r['Qué hacer']}: {r['Motivos']}")
        c = st.columns(2)
        c[0].button("🟢 Comprar más", key=f"buy-{key}", width="stretch",
                    on_click=go_trade, args=("🟢 Comprar", r["Cartera"], t, r["Cantidad"]))
        c[1].button("🔴 Vender", key=f"sell-{key}", width="stretch",
                    on_click=go_trade, args=("🔴 Vender", r["Cartera"], t, r["Cantidad"]))
        try:
            p, m, risk, _, _ = analyze(t, tipo, horizon, bench)
        except Exception as e:
            st.error(f"{t}: {e}")
            return
        analyze_button(t, tipo, r["Nombre"], fundamentals(t), p, m, risk, f"cartera-{key}", "📊 ANALIZAR ESTA POSICIÓN")


ACTION_ICONS = {"COMPRAR MÁS": "🟢", "MANTENER": "🔵", "REDUCIR": "🟠", "VENDER": "🔴"}


def render_portfolio_view(df, closes, fxs, base_ccy, key, show_cartera=False):
    total = df["Valor"].sum()
    weights = df.groupby("Ticker")["Peso"].sum().to_dict()
    pm, corr = an.portfolio_metrics(pd.DataFrame(closes), weights)
    prisk = an.risk_level(pm)
    invested = df["Coste"].sum(min_count=1)
    gp = df["G/P"].sum(min_count=1)
    today = df["Hoy"].sum(min_count=1)

    st.subheader("Resumen")
    c = st.columns(3) + st.columns(3)  # dos filas: con 6 en una sola las cifras se cortan
    c[0].metric("Valor total", f"{num(total)} {base_ccy}", help="Lo que vale hoy todo lo que tienes.")
    c[1].metric("Hoy", f"{num(today)} {base_ccy}" if pd.notna(today) else "—",
                pct(today / (total - today), sign=True) if pd.notna(today) and total != today else None,
                help="Cuánto ha ganado o perdido desde el cierre anterior de cada activo.")
    c[2].metric("Ganancia/Pérdida total", f"{num(gp)} {base_ccy}" if pd.notna(gp) else "—",
                pct(gp / invested, sign=True) if pd.notna(gp) and invested else None)
    c[3].metric("Invertido", f"{num(invested)} {base_ccy}" if pd.notna(invested) else "—",
                help="Lo que pagaste (solo filas con precio de compra), al cambio de hoy.")
    c[4].metric("Volatilidad", fmt("volatilidad", pm["volatilidad"]),
                help="Cuánto suele moverse la cartera en un año. Más alta = más sustos.")
    c[5].metric("Riesgo", f"{prisk}/5 · {an.RISK_LEVELS[prisk - 1]}",
                f"Caída máx. {fmt('max_dd', pm['max_dd'])}", delta_color="off")

    moves = df.dropna(subset=["Hoy %"]).sort_values("Hoy %")
    if not moves.empty:
        fmt_move = lambda r: f"**{r['Ticker']}** {pct(r['Hoy %'], sign=True)}"
        st.markdown("📈 **Mejores hoy:** " + " · ".join(fmt_move(r) for _, r in moves.tail(3)[::-1].iterrows())
                    + "  \n📉 **Peores hoy:** " + " · ".join(fmt_move(r) for _, r in moves.head(3).iterrows()))

    if prisk > an.PROFILE_MAX_RISK[profile]:
        st.warning(f"Esta cartera tiene más riesgo del adecuado para un perfil {profile.lower()}.")
    for t, w in weights.items():
        if w > 0.25:
            st.warning(f"Concentración: {t} pesa {pct(w, 0)} de esta cartera (> 25 %). Considera diversificar.")
    for a, b, x in [(a, b, corr.loc[a, b]) for i, a in enumerate(corr) for b in corr.columns[i + 1:] if corr.loc[a, b] > 0.8]:
        st.info(f"{a} y {b} se mueven casi igual (correlación {num(x)}): diversifican poco entre sí.")

    st.subheader("Qué hacer con cada posición")
    counts = df["Qué hacer"].value_counts()
    st.markdown(" · ".join(f"{ACTION_ICONS[a]} **{a}**: {counts.get(a, 0)}" for a in v.ACTIONS))
    st.caption(f"Reglas: valoración (solo acciones), tendencia frente a la media de 200 sesiones, riesgo para tu perfil, "
               f"pérdidas acumuladas y peso en TODO tu patrimonio (tope {pct(v.PROFILE_CAP[profile], 0)} por acción para "
               f"un perfil {profile.lower()}). En fondos solo se decide entre aportar o mantener. Es un modelo, no una orden.")

    cols = (["Cartera"] if show_cartera else []) + [
        "Ticker", "Nombre", "Qué hacer", "Valor", "Hoy %", "1 sem %", "1 mes %", "G/P", "G/P %", "Peso",
        "Cantidad", "Precio compra", "Precio actual", "Moneda", "Motivos"]
    color = lambda x: "" if pd.isna(x) else f"color: {'#2ca02c' if x >= 0 else '#d62728'}"
    for label, mask in [("📈 Acciones", df["Tipo"] == "Acciones"), ("🧺 Fondos y ETF", df["Tipo"] != "Acciones")]:
        part = df[mask]
        if part.empty:
            continue
        sub_gp = part["G/P"].sum(min_count=1)
        st.markdown(f"#### {label}")
        st.caption(f"{len(part)} posiciones · {num(part['Valor'].sum())} {base_ccy} ({pct(part['Valor'].sum() / total, 0)} de "
                   f"esta vista) · resultado {num(sub_gp) if pd.notna(sub_gp) else '—'} {base_ccy} · hoy "
                   f"{num(part['Hoy'].sum())} {base_ccy}")
        part = part.sort_values("Valor", ascending=False)
        st.caption("👆 Pincha en una fila para analizarla, comprar más o vender.")
        sel = st.dataframe(
            part[cols].assign(**{
                "Qué hacer": lambda d: d["Qué hacer"].map(lambda a: f"{ACTION_ICONS[a]} {a}")}).style
            .format({"Cantidad": lambda x: num(x, 4).rstrip("0").rstrip(","), "Precio compra": num, "Precio actual": num,
                     "Valor": num, "G/P": num, "Peso": pct, "G/P %": lambda x: pct(x, sign=True),
                     **{k: lambda x: pct(x, sign=True) for k in ("Hoy %", "1 sem %", "1 mes %")}}, na_rep="—")
            .map(color, subset=["G/P", "G/P %", "Hoy %", "1 sem %", "1 mes %"]),
            hide_index=True, width="stretch", key=f"pos-{key}-{label}", on_select="rerun", selection_mode="single-row",
            column_config={"Valor": st.column_config.Column(help=f"Valor actual en {base_ccy}."),
                           "G/P": st.column_config.Column(help=f"Ganancia o pérdida total en {base_ccy}, al cambio de hoy."),
                           "Peso": st.column_config.Column(help="Peso dentro de esta vista."),
                           "Precio compra": st.column_config.Column(help="Precio medio, en su moneda de compra."),
                           "Motivos": st.column_config.Column(width="large")},
        )
        if sel.selection.rows:
            position_actions(part.iloc[sel.selection.rows[0]], f"{key}-{label}")

    st.subheader("Reparto")
    pie = lambda labels, title: go.Figure(go.Pie(labels=labels, values=df["Valor"], hole=0.5)).update_layout(
        title=title, height=320, separators=",.", margin={"t": 40, "b": 0, "l": 0, "r": 0}, showlegend=False)
    c = st.columns(3)
    c[0].plotly_chart(pie(df["Ticker"], "Por posición"), width="stretch", key=f"pie1-{key}")
    c[1].plotly_chart(pie(df["Tipo"], "Por tipo de activo"), width="stretch", key=f"pie2-{key}")
    c[2].plotly_chart(pie(df["Sector"], "Por sector"), width="stretch", key=f"pie3-{key}")

    st.subheader("Evolución")
    period = st.radio("Periodo", ["1 mes", "3 meses", "1 año"], index=2, horizontal=True, key=f"per-{key}")
    # shortcut: usa las cantidades y el cambio de divisa de hoy para todo el periodo, no el histórico de compras
    qty = df.groupby("Ticker")["Cantidad"].sum()
    hist = pd.DataFrame(closes).ffill()
    hist = hist[hist.index > hist.index[-1] - pd.Timedelta(days={"1 mes": 31, "3 meses": 92, "1 año": 365}[period])].dropna()
    value = sum(hist[t] * qty[t] * fxs[t] for t in qty.index)
    fig = go.Figure(go.Scatter(x=value.index, y=value, mode="lines", name="Valor", line={"color": "#1f77b4"}))
    if pd.notna(invested) and invested > 0 and df["Coste"].notna().all():
        fig.add_hline(y=invested, line_dash="dot", annotation_text="Invertido")
    fig.update_layout(height=320, separators=",.", margin={"t": 10, "b": 0},
                      xaxis_tickformat="%d/%m" if period != "1 año" else "%m/%Y", yaxis_title=base_ccy)
    st.plotly_chart(fig, width="stretch", key=f"evo-{key}")
    st.caption("Lo que valdría esta cartera cada día (con las cantidades de hoy).")


ICONS = {"bien": "🟢", "mal": "🔴", "alerta": "⚠️"}


GLOSARIO = {  # explicaciones sencillas de cada fila de la tabla de resultados (claves = etiquetas de v.METRICS)
    "Ingresos": "Todo el dinero que entra por las ventas, antes de pagar nada.",
    "Crecimiento interanual": "Cuánto han subido (o bajado) las ventas respecto al año anterior.",
    "EBITDA": "Lo que gana el negocio antes de pagar intereses, impuestos y el desgaste de máquinas y edificios. Mide la caja que genera la actividad.",
    "EBIT": "Beneficio de la actividad: como el EBITDA, pero restando el desgaste (amortizaciones).",
    "Beneficio neto": "Lo que queda al final, después de pagarlo todo (costes, intereses e impuestos).",
    "Margen bruto": "De cada 100 € vendidos, cuántos quedan tras pagar lo que cuesta fabricar o comprar el producto. Más alto = más poder de precios.",
    "Margen operativo": "De cada 100 € vendidos, cuántos quedan tras pagar también sueldos, oficinas, marketing, etc.",
    "Beneficio por acción (BPA)": "Beneficio neto dividido entre el número de acciones: lo que gana la empresa por cada acción que tienes.",
    "Crecimiento BPA": "Cuánto ha subido el beneficio por acción respecto al año anterior.",
    "Flujo de caja libre": "Dinero real que sobra tras pagar el día a día y las inversiones. Sirve para dividendos, recomprar acciones o pagar deuda.",
    "Deuda neta": "Deuda menos el dinero en caja. Si es negativa, la empresa tiene más dinero que deuda.",
    "Deuda neta / EBITDA": "Cuántos años tardaría en pagar su deuda con lo que genera. Menos de 2 = cómodo; más de 3 = mucha deuda.",
    "Caja e inversiones c/p": "Dinero disponible en el banco o en inversiones que se pueden vender rápido.",
    "Liquidez (ratio corriente)": "Lo que tiene para cobrar o vender a corto plazo entre lo que debe pagar a corto. Por debajo de 1 = puede ir justa.",
    "ROE": "Rentabilidad sobre el dinero de los accionistas: cuánto gana por cada 100 € que han puesto los dueños.",
    "ROIC": "Rentabilidad sobre todo el capital invertido (accionistas + deuda). Por encima del 10 % crea valor.",
    "Payout (dividendos / beneficio)": "Parte del beneficio que reparte en dividendos. Por encima del 100 % reparte más de lo que gana.",
}


def render_analysis(t, tipo, name, info, p, m, risk):
    """Análisis completo de una acción (botón 📊 Analizar)."""
    st.subheader(f"📊 Análisis de {name}")
    st.caption("Resultado de un modelo con los supuestos que ves y puedes cambiar. No es una recomendación personal.")
    price = m["precio"]
    vol = m["volatilidad"]
    th = min(max(vol / 2, 0.08), 0.35)
    zz2 = ss.zigzag(p[p.index > p.index[-1] - pd.Timedelta(days=730)], th)
    supports = zz2.loc[zz2["Tipo"] == "Mínimo", "Precio"].tolist()

    stm = statements(t) if tipo == "Acciones" else None
    df = None
    if stm is not None and not stm["is"].empty:
        df = v.fundamentals(stm["is"], stm["bs"], stm["cf"], stm["qis"], stm["qcf"])
    financial = info.get("sector") == "Financial Services"
    fin_ccy, ccy = info.get("financialCurrency") or info.get("currency"), info.get("currency")
    fx = fx_rate(fin_ccy, ccy)
    shares = info.get("sharesOutstanding")
    fair, verdict = None, None

    if df is None:
        st.info("Sin estados financieros (ETF, cripto, divisas o materias primas): solo se muestran el encaje en "
                "cartera y los análisis técnico, macroeconómico y de riesgos.")
    else:
        # ---------- 1. Resultados ----------
        st.markdown("#### 1. Resultados financieros")
        st.markdown("💬 *¿Gana dinero la empresa y cada vez más? Mira las bolitas: 🟢 bien, 🔴 mal, ⚠️ vigilar.*")
        st.caption(f"Cifras absolutas en millones de {fin_ccy}. 'Últ. 12 m' = últimos cuatro trimestres publicados."
                   + (" En bancos y aseguradoras no se muestran EBITDA, márgenes, flujo de caja libre ni deuda neta: "
                      "la deuda es su materia prima y esas métricas no aplican." if financial else ""))
        keys = [k for k in v.METRICS if not (financial and k in v.FINANCIAL_SKIP) and df.loc[k].notna().any()]
        table = pd.DataFrame({v.METRICS[k][0]: [fmt_kind(v.METRICS[k][1], x) for x in df.loc[k]] for k in keys},
                             index=df.columns).T
        st.dataframe(table, width="stretch")  # st.dataframe no admite tooltips por fila: el glosario va debajo
        with st.expander("📖 ¿Qué significa cada término?"):
            st.markdown("\n".join(f"- **{r}:** {GLOSARIO[r]}" for r in table.index if r in GLOSARIO))
        divs = v.dividends_by_year(stm["div"])
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Lectura de los resultados**")
            for text, kind in v.comment(df, financial):
                st.markdown(f"{ICONS[kind]} {es(text) if any(ch.isdigit() for ch in text) else text}")
        with right:
            st.markdown("**Evolución del dividendo**")
            if divs.empty:
                st.write("No reparte dividendo.")
            else:
                st.dataframe(divs.style.format({"Dividendo por acción": lambda x: num(x, 3),
                                                "Crecimiento": lambda x: pct(x, sign=True)}, na_rep="—"),
                             hide_index=True, width="stretch")

        # ---------- 2. Valoración ----------
        st.markdown("#### 2. Valoración")
        st.markdown("💬 *¿Está cara o barata? Calculamos lo que debería valer y lo comparamos con su precio. "
                    "Verde = barata, rojo = cara, azul = precio justo.*")
        rf_now = float(prices("^TNX").iloc[-1]) / 100
        with st.expander("Supuestos de la valoración (editables)"):
            c = st.columns(4)
            rf = c[0].number_input("Tipo libre de riesgo (%)", value=round(rf_now * 100, 2), step=0.1, key=f"rf-{t}",
                                   help="Bono de EE. UU. a 10 años (^TNX).") / 100
            erp = c[1].number_input("Prima de riesgo (%)", value=v.ERP * 100, step=0.25, key=f"erp-{t}") / 100
            beta = c[2].number_input("Beta", value=float(info.get("beta") or 1.0), step=0.05, key=f"beta-{t}")
            g = c[3].number_input("Crecimiento FCF 5 años (%)",
                                  value=round(v.default_growth(df) * 100, 1),
                                  step=0.5, key=f"g-{t}", help="Por defecto: crecimiento histórico de ventas (entre -5 % y 15 %).") / 100
        val = v.estimate_value(df, p, price, shares, beta, rf, fx, financial, g, erp)
        rate, hist = val["rate"], val["hist"]
        if fx is None:
            st.warning(f"No se pudo obtener el cambio {fin_ccy}/{ccy}: no se puede comparar el valor con el precio.")
        else:
            fair, verdict, margin, upside = val["fair"], val["verdict"], val["margin"], val["upside"]
            if fair:
                banner = {"INFRAVALORADA": st.success, "SOBREVALORADA": st.error}.get(verdict, st.info)
                banner(f"**{verdict}** · valor razonable {num(fair)} {ccy} frente a {num(price)} {ccy} "
                       f"(potencial {pct(upside, sign=True)})")
            c = st.columns(4)
            c[0].metric("Precio actual", num(price), help="Lo que cuesta hoy una acción en bolsa.")
            c[1].metric("Valor razonable", num(fair) if fair else "—",
                        help="Lo que debería valer según el modelo: media de los dos métodos de la tabla de abajo.")
            c[2].metric("Veredicto", verdict.capitalize(),
                        help="Cara si el precio supera en más de un 15 % al valor razonable; barata si está más de un 15 % por debajo.")
            c[3].metric("Potencial", pct(upside, sign=True) if upside is not None else "—",
                        f"Margen de seguridad {pct(margin)}" if margin is not None else None, delta_color="off",
                        help="Cuánto subiría (o bajaría) la acción si llegase a su valor razonable. "
                             "Margen de seguridad = cuánto más barata que su valor está.")
            methods = [("DCF (flujo de caja libre descontado)", val["dcf"],
                        "No aplica a bancos" if financial else f"WACC {pct(rate)}, crecimiento {pct(g)}, perpetuo {pct(v.TERMINAL_GROWTH)}")]
            methods += [(f"Múltiplo {k} (mediana histórica)", x, "") for k, x in val["parts"].items()]
            st.dataframe(pd.DataFrame([{"Método": a, "Valor por acción": num(b) if b else "—", "Notas": n}
                                       for a, b, n in methods]), hide_index=True, width="stretch",
                         column_config={"Método": st.column_config.TextColumn(help=(
                             "DCF: suma el dinero que generará en el futuro, traído a valor de hoy. "
                             "Múltiplos: aplica el precio que el mercado solía pagar por ella (PER = precio / beneficio, "
                             "P/FCF = precio / caja libre, EV/EBITDA = valor total / EBITDA, P/VC = precio / patrimonio)."))})
            if not fair:
                st.info("No hay datos suficientes para valorar (beneficio y flujo de caja negativos): "
                        "en empresas en pérdidas usa el análisis de escenarios.")
            if not hist.empty:
                st.caption("Múltiplos al cierre de cada año")
                st.dataframe(hist.style.format({k: lambda x: num(x, 1) for k in ("PER", "P/FCF", "EV/EBITDA", "P/VC")},
                                               na_rep="—"), hide_index=True, width="stretch")

    # ---------- 3. Entrada ----------
    st.markdown("#### 3. Estrategia de entrada")
    st.markdown("💬 *No compres todo de golpe: compra por partes a estos precios. "
                "Si baja del nivel de invalidación, la idea ha fallado.*")
    tramos, stop = v.entry_plan(price, fair, supports, m["sma200"])
    if verdict == "SOBREVALORADA":
        st.warning("Al precio actual el modelo no ve margen de seguridad: los tramos marcan dónde empezaría a tenerlo.")
    st.dataframe(pd.DataFrame([{"Tramo": i, "Precio": num(px), "Parte del capital": pct(w, 0),
                                "Distancia al precio": pct(px / price - 1, sign=True), "Motivo": why}
                               for i, (px, w, why) in enumerate(tramos, 1)]), hide_index=True, width="stretch",
                 column_config={
                     "Precio": st.column_config.TextColumn(help="Precio al que comprar esta parte (orden limitada)."),
                     "Parte del capital": st.column_config.TextColumn(
                         help="Qué parte del dinero que vas a meter en esta acción compras en este tramo."),
                     "Motivo": st.column_config.TextColumn(
                         help="Soporte = precio donde antes dejó de bajar. Media 200 = precio medio de los últimos 200 días.")})
    st.write(f"**Invalidación de la tesis:** un cierre por debajo de {num(stop)} ({pct(stop / price - 1, sign=True)}) "
             "indicaría que el análisis falla; conviene revisarlo antes de seguir comprando.")

    # ---------- 4. Encaje en cartera ----------
    st.markdown("#### 4. Encaje en tu cartera")
    st.markdown("💬 *¿Te conviene a ti? Revisa si encaja con lo que ya tienes y cuánto dinero meter como máximo.*")
    render_fit(t, tipo, info, vol, risk)

    # ---------- 5. Análisis adicional ----------
    st.markdown("#### 5. Análisis adicional")
    st.markdown("💬 *Elige qué quieres ver más a fondo.*")
    kinds = (["Crecimiento", "Macroeconómico", "Técnico", "Riesgos", "Escenarios"] if df is not None
             else ["Macroeconómico", "Técnico", "Riesgos"])
    kind = st.radio("Tipo de análisis", kinds, horizontal=True, key=f"kind-{t}")
    if kind == "Crecimiento":
        render_growth(df, info, price, fx)
    elif kind == "Macroeconómico":
        render_macro(p, info)
    elif kind == "Técnico":
        render_technical(p, m, zz2, t)
    elif kind == "Riesgos":
        render_risks(df, m, info, price, financial)
    else:
        render_scenarios(t, df, price, fx, financial, shares, rate, hist)


def render_fit(t, tipo, info, vol, risk):
    cart = st.session_state.get("cartera")
    risk_ok = risk <= an.PROFILE_MAX_RISK[profile]
    if not cart:
        w, _ = v.position_size(profile, vol)
        st.info(f"Carga tu cartera en la pestaña 💼 Mi cartera para ver si encaja y cuánto dinero destinar. "
                f"Sin ella, la regla para un perfil {profile.lower()} con esta volatilidad ({pct(vol)}) "
                f"sugiere no superar el {pct(w)} de tu patrimonio invertido.")
        return
    weights, sectors, total = cart["pesos"], cart["sectores"], cart["total"]
    closes = {tk: prices(tk) for tk in set(weights) | {t}}
    px = pd.DataFrame(closes).ffill()
    rets = px[px.index.dayofweek < 5].pct_change().dropna().tail(504)  # 2 años
    new_sector = ss.SECTORS.get(info.get("sector")) or (tipo if tipo != "Acciones" else info.get("sector"))
    w0, _ = v.position_size(profile, vol)
    fit = v.portfolio_fit(rets, weights, sectors, t, new_sector, w0, risk_ok)
    max_corr = fit["correlaciones"].max() if not fit["correlaciones"].empty else None
    w, amount = v.position_size(profile, vol, total, max_corr)
    fit = v.portfolio_fit(rets, weights, sectors, t, new_sector, w, risk_ok)
    style = cart.get("estilo") or {}
    bc = st.session_state.get("base_ccy", "EUR")
    typical = style.get("posicion_tipica")
    # tamaño ajustado a tu forma de invertir: no más de 1,5 veces tu posición típica en acciones
    adjusted = min(amount, 1.5 * typical) if typical and tipo == "Acciones" else amount
    c = st.columns(4)
    c[0].metric("Veredicto", fit["veredicto"].capitalize())
    c[1].metric("Tamaño sugerido", f"{num(adjusted)} {bc}", f"{pct(adjusted / total)} de tu patrimonio", delta_color="off",
                help=f"Por reglas de tu perfil saldría {num(amount)} {bc}; se limita a 1,5 veces tu posición típica "
                     f"en acciones ({num(typical) if typical else '—'} {bc}) para no romper tu forma de invertir.")
    c[2].metric("Volatilidad de la cartera", pct(fit["vol_despues"]) if fit["vol_despues"] else "—",
                f"antes {pct(fit['vol_antes'])}" if fit["vol_antes"] else None, delta_color="off")
    c[3].metric(f"Peso en {new_sector or 'su sector'}", pct(fit["sector_despues"]))
    if t in weights:
        st.info(f"Ya tienes esta acción ({pct(weights[t])} de la cartera). El tamaño sugerido es el peso total "
                "recomendado: compra solo la diferencia si estás por debajo.")
    for r in fit["motivos"]:
        st.markdown(f"- {r}")
    if style:
        st.markdown("**🧭 Según tu forma de invertir**")
        st.caption(f"Tus 3 carteras: {pct(style['peso_fondos'], 0)} en fondos/ETF, {pct(style['peso_tecnologia'], 0)} en "
                   f"acciones tecnológicas, {pct(style['peso_especulativas'], 0)} en {style['n_especulativas']} apuestas "
                   f"especulativas (pequeñas o en pérdidas). Posición típica en acciones: {num(typical) if typical else '—'} {bc}.")
        if tipo == "Acciones" and is_speculative(info):
            gps = style.get("gp_especulativas")
            if gps is not None and gps < -0.2:
                st.warning(f"⚠️ Es una apuesta especulativa (pequeña o en pérdidas). Tus apuestas de este tipo pierden de "
                           f"media un {pct(-gps, 0)}: estás repitiendo un patrón que hoy te cuesta dinero. "
                           "Si entras, hazlo con una posición pequeña.")
            else:
                st.info("Es una apuesta especulativa (pequeña o en pérdidas): mantén la posición pequeña.")
        mcap = info.get("marketCap") or 0
        if tipo == "Acciones" and info.get("country") == "United States" and mcap > 15e9 and style["peso_indice_eeuu"] > 0:
            st.info(f"Ya tienes un {pct(style['peso_indice_eeuu'], 0)} de tu patrimonio en fondos indexados de EE. UU. que "
                    "probablemente ya incluyen esta empresa: comprarla aparte aumenta tu exposición a ella.")
        if typical and amount > 2 * typical and tipo == "Acciones":
            st.caption(f"El tamaño por reglas ({num(amount)} {bc}) sería más del doble de lo que sueles meter por acción.")
    st.caption(f"Regla: tope de {pct(v.PROFILE_CAP[profile], 0)} por posición para un perfil {profile.lower()}, reducido si "
               f"la volatilidad supera el {pct(v.TARGET_VOL, 0)} y a la mitad si se mueve casi igual que algo que ya tienes.")
    if not fit["correlaciones"].empty:
        st.dataframe(fit["correlaciones"].rename("Correlación").rename_axis("Posición").reset_index()
                     .style.format({"Correlación": num}), hide_index=True)


def render_growth(df, info, price, fx):
    annual = df[[c for c in df.columns if c != "Últ. 12 m"]]
    rows = []
    for k, label in (("ingresos", "Ingresos"), ("bpa", "Beneficio por acción"), ("fcf", "Flujo de caja libre")):
        g = v.cagr(annual.loc[k])
        rows.append({"Métrica": label, "Crecimiento anual compuesto": pct(g) if g is not None else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    capex, ocf = v.latest(df, "_capex"), v.latest(df, "_ocf")
    eps, g_eps = v.latest(df, "bpa"), v.cagr(annual.loc["bpa"])
    c = st.columns(2)
    c[0].metric("Reinversión (capex / flujo operativo)", pct(-capex / ocf) if capex and ocf and ocf > 0 else "—")
    per = price / (eps * (fx or 1)) if eps and eps > 0 else None
    peg = per / (g_eps * 100) if per and g_eps and g_eps > 0 else None
    c[1].metric("PEG (PER / crecimiento del BPA)", num(peg) if peg else "—",
                ("Barato para su crecimiento" if peg < 1 else "Caro para su crecimiento" if peg > 2 else "Razonable")
                if peg else None, delta_color="off")
    fig = go.Figure()
    fig.add_bar(x=annual.columns, y=annual.loc["ingresos"] / 1e6, name="Ingresos")
    fig.add_bar(x=annual.columns, y=annual.loc["beneficio"] / 1e6, name="Beneficio neto")
    fig.update_layout(height=320, barmode="group", separators=",.", margin={"t": 30, "b": 10},
                      title="Ingresos y beneficio (millones)", legend={"orientation": "h"},
                      yaxis={"tickformat": ",.0f"}, xaxis={"type": "category"})  # sin sufijos "k"/"M" en inglés
    st.plotly_chart(fig, width="stretch")


def render_macro(p, info):
    factors = [("Tipos de interés (bono EE. UU. 10 años)", "^TNX", True, "punto de rentabilidad"),
               ("Dólar (índice DXY)", "DX-Y.NYB", False, "% del dólar"),
               ("Petróleo (WTI)", "CL=F", False, "% del petróleo")]
    rows = []
    for label, tk, is_rate, unit in factors:
        try:
            b, c = v.sensitivity(p, prices(tk), is_rate)
        except Exception:
            b, c = None, None
        # tipos: b = rentabilidad por +1 punto; resto: b = % de la acción por +1 % del factor
        move = pct(b if is_rate else b / 100, 2, sign=True) if b is not None else None
        rows.append({"Factor": label, "Correlación": num(c) if c is not None else "—",
                     "Lectura": f"Por cada +1 {unit}, la acción se ha movido de media {move}" if move else "Sin datos"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Calculado con rentabilidades semanales de los últimos 5 años. Correlaciones bajas (< 0,3) "
               "indican que ese factor apenas explica sus movimientos.")
    cycle = v.SECTOR_CYCLE.get(info.get("sector"))
    if cycle:
        st.markdown(f"**Ciclo del sector:** {cycle}")


def render_technical(p, m, zz, t):
    pp = p[p.index > p.index[-1] - pd.Timedelta(days=365)]
    fig = price_chart(pp, t)
    z = zz[zz["Fecha"] >= pp.index[0]]
    fig.add_scatter(x=z["Fecha"], y=z["Precio"], mode="markers", name="Inflexión", marker={"size": 9})
    st.plotly_chart(fig, width="stretch")
    line, signal = v.macd(p)
    rsi = m["rsi"]
    price = m["precio"]
    sup = zz.loc[(zz["Tipo"] == "Mínimo") & (zz["Precio"] < price), "Precio"]
    res = zz.loc[(zz["Tipo"] == "Máximo") & (zz["Precio"] > price), "Precio"]
    readings = [
        ("Tendencia", "Alcista (precio sobre la media de 200)" if m["sma200"] and price > m["sma200"]
         else "Bajista (precio bajo la media de 200)" if m["sma200"] else "—"),
        ("Medias", "Cruce dorado (50 > 200)" if m["sma50"] and m["sma200"] and m["sma50"] > m["sma200"]
         else "Cruce de la muerte (50 < 200)" if m["sma200"] else "—"),
        ("RSI (14)", f"{num(rsi, 0)}: " + ("sobrecompra" if rsi > 70 else "sobreventa" if rsi < 30 else "zona neutral")),
        ("MACD", "Alcista (MACD sobre su señal)" if line.iloc[-1] > signal.iloc[-1] else "Bajista (MACD bajo su señal)"),
        ("Soporte más cercano", num(sup.max()) if not sup.empty else "Sin soporte reciente"),
        ("Resistencia más cercana", num(res.min()) if not res.empty else "En máximos: sin resistencia previa"),
    ]
    st.dataframe(pd.DataFrame(readings, columns=["Indicador", "Lectura"]), hide_index=True, width="stretch")


def render_risks(df, m, info, price, financial):
    rows = [("Volatilidad anual", pct(m["volatilidad"]), "Alta" if m["volatilidad"] > 0.30 else "Moderada" if m["volatilidad"] > 0.18 else "Baja"),
            ("Caída máxima (5 años)", pct(m["max_dd"]), "Requiere mucho estómago" if m["max_dd"] < -0.4 else ""),
            ("VaR 95 % diario", pct(m["var95"]), "Pérdida que se supera 1 de cada 20 días"),
            ("Beta frente al índice", num(m["beta"]) if m["beta"] is not None else "—",
             "Amplifica el mercado" if m["beta"] and m["beta"] > 1.2 else "Más tranquila que el mercado" if m["beta"] and m["beta"] < 0.8 else "")]
    if df is not None and not financial:
        de = v.latest(df, "deuda_ebitda")
        ebit, interest = v.latest(df, "ebit"), v.latest(df, "_intereses")
        cov = ebit / abs(interest) if ebit and interest else None
        z = v.altman_z(df, info.get("marketCap"))
        rows += [("Deuda neta / EBITDA", num(de) + "x" if de is not None else "—",
                  "Apalancamiento alto" if de and de > 3 else "Sano" if de is not None else ""),
                 ("Cobertura de intereses (EBIT / intereses)", num(cov, 1) + "x" if cov else "—",
                  "Ajustada" if cov and cov < 3 else "Holgada" if cov else ""),
                 ("Altman Z", num(z) if z is not None else "—",
                  ("Zona segura" if z > 2.99 else "Zona gris" if z > 1.81 else "Riesgo de quiebra elevado") if z is not None else "")]
    st.dataframe(pd.DataFrame(rows, columns=["Riesgo", "Valor", "Lectura"]), hide_index=True, width="stretch")


def render_scenarios(t, df, price, fx, financial, shares, rate0, hist):
    annual = df[[c for c in df.columns if c != "Últ. 12 m"]]
    rev0 = v.latest(df, "ingresos")
    base_key = "beneficio" if financial else "fcf"
    margins = (annual.loc[base_key] / annual.loc["ingresos"]).dropna().tail(3)
    m0 = float(margins.mean()) if not margins.empty else 0.05
    g0 = min(max(v.cagr(annual.loc["ingresos"]) or 0.03, -0.05), 0.15)
    mult_col = "PER" if financial else "P/FCF"
    med = hist[mult_col].median() if not hist.empty and mult_col in hist else None
    x0 = float(min(max(med if med and pd.notna(med) else 15, 6), 35))
    defaults = {"Pesimista": (g0 - 0.03, m0 - 0.02, rate0 + 0.01, x0 * 0.75),
                "Central": (g0, m0, rate0, x0),
                "Optimista": (g0 + 0.03, m0 + 0.02, rate0 - 0.01, x0 * 1.25)}
    st.caption(f"Valor por acción en 5 años descontado al presente: ventas × margen de {'beneficio neto' if financial else 'flujo de caja libre'}, "
               f"y salida a un múltiplo {mult_col}. Edita los supuestos de cada escenario.")
    cols, results = st.columns(3), {}
    for col, (name, (g, mg, r, x)) in zip(cols, defaults.items()):
        with col:
            st.markdown(f"**{name}**")
            g = st.number_input("Crecimiento ventas (%)", value=round(g * 100, 1), step=0.5, key=f"sg-{t}-{name}") / 100
            mg = st.number_input("Margen (%)", value=round(mg * 100, 1), step=0.5, key=f"sm-{t}-{name}") / 100
            r = st.number_input("Tasa de descuento (%)", value=round(r * 100, 1), step=0.25, key=f"sr-{t}-{name}") / 100
            x = st.number_input(f"Múltiplo {mult_col} de salida", value=round(x, 1), step=0.5, key=f"sx-{t}-{name}")
            val = v.scenario_value(rev0, g, mg, r, x, 0 if financial else v.latest(df, "deuda_neta"), shares)
            val = val * fx if val is not None and fx else None
            results[name] = val
            st.metric("Valor por acción", num(val) if val else "—",
                      pct(val / price - 1, sign=True) if val else None)
    if all(results.values()):
        fig = go.Figure(go.Bar(x=list(results), y=list(results.values()), marker_color=["#d62728", "#7f7f7f", "#2ca02c"]))
        fig.add_hline(y=price, line_dash="dot", annotation_text="Precio actual")
        fig.update_layout(height=300, separators=",.", margin={"t": 30, "b": 10})
        st.plotly_chart(fig, width="stretch")


def search_tab():
    st.info("**Cómo se usa:** ① escribe el nombre de una empresa (por ejemplo *Inditex*) → "
            "② elige la correcta en la lista → ③ pulsa el botón grande **📊 ANALIZAR ESTA ACCIÓN**.")
    q = st.text_input("① Escribe el nombre o el ticker", "Apple", key="search",
                      help="Si no aparece, escribe el ticker exacto de Yahoo: ITX.MC (Madrid), MC.PA (París), BTC-USD...")
    matches = search_tickers(q.strip()) if q.strip() else []
    if not matches:
        st.info("Sin resultados.")
        return
    opts = {f"{x['symbol']} · {x.get('shortname') or x.get('longname') or ''} · {x.get('exchange', '')}": x for x in matches}
    hit = opts[st.selectbox("② Elige la acción", list(opts))]
    t, tipo = hit["symbol"], QUOTE_TYPES.get(hit.get("quoteType"), "Acciones")
    try:
        p, m, risk, score, why = analyze(t, tipo, horizon, bench)
    except Exception as e:
        st.error(f"{t}: {e}")
        return
    info = fundamentals(t)
    name = info.get("longName") or hit.get("shortname") or t
    ceo, ceo_title = ss.find_ceo(info)

    # --- Ficha ---
    st.header(name)
    sector = ss.SECTORS.get(info.get("sector"))
    country = ss.COUNTRIES.get(info.get("country"), info.get("country"))
    st.caption(" · ".join(str(x) for x in [t, sector, country, info.get("currency")] if x))
    open_ = analyze_button(t, tipo, name, info, p, m, risk, "buscador", "📊 ③ ANALIZAR ESTA ACCIÓN", show=False)
    c = st.columns(4)
    c[0].metric("Precio", fmt("precio", m["precio"]), fmt("r_1m", m["r_1m"]) + " (1 mes)")
    c[1].metric("Capitalización", f"{num(info['marketCap'] / 1e9, 1)} mil M" if info.get("marketCap") else "—")
    c[2].metric("CEO", ceo or "—", help=ceo_title)
    target = info.get("targetMeanPrice")
    rec = info.get("recommendationKey")
    c[3].metric("Consenso analistas", ss.RECOMMENDATIONS.get(rec, "—"),
                f"Precio objetivo {num(target)}" if target else None, delta_color="off")
    if tipo == "Acciones":
        st.write(ss.describe(info, name))
    if open_:
        with st.container(border=True):
            render_analysis(t, tipo, name, info, p, m, risk)

    # --- Gráfico con puntos de inflexión ---
    period = st.radio("Periodo", ["6M", "1A", "3A", "5A"], index=2, horizontal=True)
    pp = p[p.index > p.index[-1] - pd.Timedelta(days={"6M": 182, "1A": 365, "3A": 1095, "5A": 1826}[period])]
    th = min(max(m["volatilidad"] / 2, 0.08), 0.35)  # giro relevante = media volatilidad anual
    zz = ss.zigzag(pp, th)
    fig = price_chart(pp, t)
    fig.add_scatter(x=zz["Fecha"], y=zz["Precio"], mode="markers+text", name="Inflexión",
                    text=zz["Tipo"], textposition="top center",
                    marker={"size": 10, "color": ["#2ca02c" if x == "Mínimo" else "#d62728" for x in zz["Tipo"]]})
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Puntos de inflexión")
        st.caption(f"Giros de más del {pct(th, 0)} (la mitad de su volatilidad anual). "
                   "Cruza las fechas con las noticias para ver qué los provocó.")
        st.dataframe(zz.style.format({"Fecha": fecha, "Precio": num, "Cambio hasta siguiente": lambda v: pct(v, sign=True)}),
                     hide_index=True, width="stretch")
    with right:
        st.subheader("Mayores subidas y bajadas (1 año)")
        ups, downs = ss.biggest_moves(p)
        moves = pd.concat([ups, downs]).rename("Movimiento").rename_axis("Fecha").reset_index()
        st.dataframe(moves.style.format({"Fecha": fecha, "Movimiento": lambda v: pct(v, 2, sign=True)}),
                     hide_index=True, width="stretch")

    # --- Resultados ---
    st.subheader("Presentación de resultados")
    cal, past = earnings(t)
    next_dates = cal.get("Earnings Date") or []
    if next_dates:
        eps = cal.get("Earnings Average")
        st.write(f"Próxima: **{fecha(next_dates[0])}**" + (f" · BPA esperado {num(eps)}" if eps else ""))
    if past is not None and not past.empty:
        st.dataframe(past.head(8).rename(columns=ss.EARNINGS_COLUMNS).rename_axis("Fecha").reset_index()
                     .style.format({"Fecha": fecha, **{c: num for c in ss.EARNINGS_COLUMNS.values()}}, na_rep="—"),
                     hide_index=True, width="stretch")
    if not next_dates and (past is None or past.empty):
        st.write("Sin calendario de resultados (normal en ETF, cripto, divisas y materias primas).")

    # --- Riesgo ---
    st.subheader("Riesgo y puntuación")
    render_detail(t, p, m, risk, score, why, chart=False)

    # --- Noticias ---
    st.subheader("Últimas noticias en español (30 días)")
    items = news(ss.clean_company_name(name) if looks_like_ticker(q.strip()) else q.strip())
    show_news(items)
    if not items:
        st.write("No hay noticias recientes en español.")



def show_news(items):
    """Cada noticia como tarjeta: foto, titular, fuente, fecha y resumen, para leerla sin abrir el enlace."""
    for n in items:
        with st.container(border=True):
            img, txt = st.columns([1, 3]) if n.get("imagen") else (None, st.container())
            if img:
                img.image(n["imagen"] + "&w=320&h=180&c=14", width="stretch")
            txt.markdown(f"**{n['titulo']}**")
            txt.caption(f"{n['fuente']} · {n['fecha']:%d/%m/%Y}")
            if n.get("resumen"):
                txt.write(n["resumen"])
            txt.markdown(f"[Leer completa ↗]({n['url']})")


NEWS_TOPICS = {"Bolsa en general": "bolsa mercados", "Ibex 35": "Ibex 35", "Wall Street": "Wall Street",
               "Bancos centrales y tipos": "BCE Reserva Federal tipos de interés", "Criptomonedas": "bitcoin criptomonedas",
               "Materias primas": "petróleo oro materias primas"}


def news_tab():
    st.info("**Noticias en español de los últimos 30 días.** Elige un tema o mira las de tu cartera.")
    holdings = sorted(st.session_state.get("cartera", {}).get("pesos", {}))
    topic = st.radio("Tema", (["💼 Mi cartera"] if holdings else []) + list(NEWS_TOPICS), horizontal=True)
    if topic == "💼 Mi cartera":
        for t in holdings:
            name = fundamentals(t).get("longName") or t
            with st.expander(f"{name} ({t})", expanded=len(holdings) <= 3):
                items = news(ss.clean_company_name(name))[:6]
                show_news(items)
                if not items:
                    st.write("Sin noticias recientes.")
        return
    items = news(NEWS_TOPICS[topic])
    show_news(items)
    if not items:
        st.write("Sin noticias recientes (o no hay conexión).")


def markets_tab():
    for tab, (tipo, default) in zip(st.tabs(list(TABS)), TABS.items()):
        with tab:
            asset_tab(tipo, default)


def after_operation(msg):
    """Recarga la cartera en toda la app tras una compra, venta o deshacer."""
    st.session_state["cartera_base"] = brokers.load_positions()
    st.session_state["editor_v"] = st.session_state.get("editor_v", 0) + 1
    st.session_state.pop("cartera", None)
    st.session_state["op_msg"] = msg
    st.rerun()


def trade_tab():
    st.info("**Registra aquí lo que compras o vendes** y tu cartera se actualiza sola. Antes de confirmar una compra "
            "te digo qué opino de ella. La app no envía órdenes a ningún bróker: la operación hazla tú en tu bróker.")
    if msg := st.session_state.pop("op_msg", None):
        st.success(msg)
    pos = brokers.load_positions()
    carteras = sorted(pos["Cartera"].dropna().unique()) or [brokers.DEFAULT_PORTFOLIO]
    op = st.radio("¿Qué vas a hacer?", ["🟢 Comprar", "🔴 Vender"], horizontal=True, key="op_tipo")

    if op == "🟢 Comprar":
        c = st.columns(2)
        cart = c[0].selectbox("Cartera", carteras + ["➕ Nueva cartera…"], key="op_cartera")
        if cart == "➕ Nueva cartera…":
            cart = c[1].text_input("Nombre de la nueva cartera", key="op_nueva").strip()
        q = st.text_input("Acción, fondo o ETF (nombre o ticker)", key="op_q")
        matches = search_tickers(q.strip()) if q.strip() else []
        if not matches:
            st.caption("Escribe un nombre o ticker para buscarlo." if not q.strip() else "Sin resultados.")
            return
        opts = {f"{x['symbol']} · {x.get('shortname') or x.get('longname') or ''} · {x.get('exchange', '')}": x for x in matches}
        hit = opts[st.selectbox("Elige", list(opts), key="op_hit")]
        t, tipo = hit["symbol"], QUOTE_TYPES.get(hit.get("quoteType"), "Acciones")
        try:
            p, m, risk, score, _ = analyze(t, tipo, horizon, bench)
        except Exception as e:
            st.error(f"{t}: {e}")
            return
        info = fundamentals(t)
        qccy = info.get("currency") or "USD"
        held = pos[(pos["Cartera"] == cart) & (pos["Ticker"] == t)]
        held_ccy = held["Moneda compra"].iloc[0] if not held.empty and isinstance(held["Moneda compra"].iloc[0], str) else None
        c = st.columns(3)
        ccys = list(dict.fromkeys([held_ccy or qccy, qccy, "EUR", "USD"]))
        ccy = c[0].selectbox("Moneda del precio", ccys, key=f"op_ccy-{t}",
                             disabled=held_ccy is not None, help="Si ya la tienes, se usa la misma moneda que en tu cartera.")
        fx_q = fx_rate(qccy, ccy) if qccy != "GBp" else (to_base("GBp", ccy))
        px_now = m["precio"] * (fx_q or 1)
        price = c[1].number_input(f"Precio ({ccy})", min_value=0.0, value=float(round(px_now, 4)), format="%.4f", key=f"op_px-{t}")
        mode = c[2].radio("Indicar por", ["Cantidad", "Importe"], horizontal=True, key="op_mode")
        if mode == "Cantidad":
            qty = st.number_input("Cantidad (acciones / participaciones)", min_value=0.0, value=1.0, key=f"op_qty-{t}")
        else:
            amount = st.number_input(f"Importe a invertir ({ccy})", min_value=0.0, value=1000.0, step=100.0, key=f"op_amt-{t}")
            qty = amount / price if price else 0.0
            st.caption(f"Equivale a {num(qty, 4)} títulos.")

        st.markdown(f"#### 🧠 Mi opinión sobre comprar {info.get('shortName') or t}")
        if tipo == "Acciones":
            verdict = stock_valuation(t)
            st.write(f"**Valoración:** {verdict.lower() if verdict else 'sin datos suficientes para valorarla'}.")
        if not held.empty:
            q0, p0 = float(held["Cantidad"].iloc[0]), held["Precio compra"].iloc[0]
            if pd.notna(p0) and qty:
                new_avg = (q0 * p0 + qty * price) / (q0 + qty)
                st.write(f"Ya tienes {num(q0, 4)} en {cart} a {num(p0)} {ccy}: tu precio medio pasaría a **{num(new_avg)} {ccy}**"
                         f" ({'promedias a la baja' if price < p0 else 'promedias al alza'}).")
        ensure_cartera_state()
        render_fit(t, tipo, info, m["volatilidad"], risk)
        st.write(f"**Resumen:** {num(qty, 4)} × {num(price)} {ccy} = **{num(qty * price)} {ccy}** en {cart or '—'}.")
        if st.button("✅ Confirmar compra y añadir a mi cartera", type="primary", disabled=not (cart and qty > 0 and price > 0)):
            try:
                new = brokers.apply_buy(pos, cart, t, tipo, qty, price, ccy)
            except ValueError as e:
                st.error(str(e))
                return
            brokers.record_operation(new, [pd.Timestamp.now().strftime("%d/%m/%Y %H:%M"), "Compra", cart, t, qty, price, ccy, None])
            after_operation(f"Compra registrada: {num(qty, 4)} {t} a {num(price)} {ccy} en {cart}.")
    else:
        if pos.empty:
            st.write("No tienes posiciones que vender.")
        else:
            c = st.columns(2)
            cart = c[0].selectbox("Cartera", carteras, key="op_cartera_v")
            mine = pos[pos["Cartera"] == cart]
            rows = {pos_label(r["Ticker"], r["Cantidad"]): r for _, r in mine.iterrows()}
            r = rows[c[1].selectbox("Posición", list(rows), key="op_pos_v")]
            t, held = r["Ticker"], float(r["Cantidad"])
            info = fundamentals(t)
            qccy = info.get("currency") or "USD"
            ccy = r["Moneda compra"] if isinstance(r["Moneda compra"], str) and r["Moneda compra"] else qccy
            try:
                px_now = float(prices(t).iloc[-1]) * ((fx_rate(qccy, ccy) if qccy != "GBp" else to_base("GBp", ccy)) or 1)
            except Exception:
                px_now = 0.0
            c = st.columns(2)
            how = c[0].radio("¿Cuánto?", ["Todo", "Una parte (cantidad)", "Una parte (%)"], key="op_how")
            if how == "Todo":
                qty = held
            elif how == "Una parte (%)":
                qty = held * c[1].slider("Porcentaje a vender", 1, 100, 50, key="op_pct") / 100
            else:
                qty = c[1].number_input("Cantidad a vender", min_value=0.0, max_value=held, value=held / 2, key=f"op_qv-{t}")
            price = st.number_input(f"Precio de venta ({ccy})", min_value=0.0, value=float(round(px_now, 4)), format="%.4f",
                                    key=f"op_pv-{t}")
            avg = r["Precio compra"]
            if pd.notna(avg):
                res = (price - avg) * qty
                (st.success if res >= 0 else st.error)(
                    f"Vendes {num(qty, 4)} de {num(held, 4)} títulos. Precio medio {num(avg)} {ccy} → resultado de esta venta: "
                    f"**{num(res)} {ccy}** ({pct(price / avg - 1, sign=True)}).")
            if st.button("✅ Confirmar venta y quitar de mi cartera", type="primary", disabled=not (qty > 0 and price > 0)):
                try:
                    new, res = brokers.apply_sell(pos, cart, t, qty, price)
                except ValueError as e:
                    st.error(str(e))
                    return
                brokers.record_operation(new, [pd.Timestamp.now().strftime("%d/%m/%Y %H:%M"), "Venta", cart, t, qty, price, ccy, res])
                after_operation(f"Venta registrada: {num(qty, 4)} {t} a {num(price)} {ccy}"
                                + (f" · resultado {num(res)} {ccy}." if res is not None else "."))

    st.divider()
    st.subheader("📜 Historial de operaciones")
    ops = brokers.load_operations()
    if ops.empty:
        st.caption("Aún no has registrado operaciones.")
        return
    st.dataframe(ops.iloc[::-1].style.format({"Cantidad": lambda x: num(x, 4), "Precio": num,
                                              "Resultado": lambda x: num(x) if pd.notna(x) else "—"}),
                 hide_index=True, width="stretch")
    last = ops.iloc[-1]
    if st.button(f"↩️ Deshacer la última ({last['Operación'].lower()} de {last['Ticker']})"):
        done = brokers.undo_last()
        if done:
            after_operation(f"Deshecha: {done['Operación'].lower()} de {done['Ticker']}.")
        else:
            st.warning("No se puede deshacer (solo se guarda la última operación).")


SECTIONS = {"🔎 Buscador": search_tab, "📰 Noticias": news_tab, "💼 Mi cartera": portfolio_tab,
            "🛒 Compra y venta": trade_tab, "📊 Mercados": markets_tab}

with menu_slot.popover("☰", help="Menú: Buscador, Noticias, Mi cartera, Compra y venta, Mercados"):
    st.radio("Ir a", list(SECTIONS), key="seccion", label_visibility="collapsed")
section = st.session_state.get("seccion", "🔎 Buscador")
st.header(section, divider="red")
if section != "💼 Mi cartera":
    ensure_cartera_state()
SECTIONS[section]()
