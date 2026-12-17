"""Buscador de acciones: puntos de inflexión, mayores movimientos, CEO, noticias en español y traducciones."""
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, urlparse

import pandas as pd
import requests

SECTORS = {
    "Technology": "Tecnología", "Healthcare": "Salud", "Financial Services": "Servicios financieros",
    "Consumer Cyclical": "Consumo cíclico", "Consumer Defensive": "Consumo defensivo", "Industrials": "Industria",
    "Energy": "Energía", "Utilities": "Servicios públicos", "Real Estate": "Inmobiliario",
    "Basic Materials": "Materiales básicos", "Communication Services": "Telecomunicaciones y medios",
}
COUNTRIES = {
    "United States": "Estados Unidos", "Spain": "España", "Germany": "Alemania", "France": "Francia",
    "Netherlands": "Países Bajos", "United Kingdom": "Reino Unido", "Italy": "Italia", "Switzerland": "Suiza",
    "Portugal": "Portugal", "Belgium": "Bélgica", "Ireland": "Irlanda", "Sweden": "Suecia", "Denmark": "Dinamarca",
    "Norway": "Noruega", "Finland": "Finlandia", "Japan": "Japón", "China": "China", "Hong Kong": "Hong Kong",
    "Taiwan": "Taiwán", "South Korea": "Corea del Sur", "India": "India", "Canada": "Canadá", "Mexico": "México",
    "Brazil": "Brasil", "Argentina": "Argentina", "Chile": "Chile", "Colombia": "Colombia", "Peru": "Perú",
    "Australia": "Australia", "Israel": "Israel", "Luxembourg": "Luxemburgo", "Austria": "Austria",
}
RECOMMENDATIONS = {
    "strong_buy": "Compra fuerte", "buy": "Comprar", "hold": "Mantener",
    "underperform": "Infraponderar", "sell": "Vender", "strong_sell": "Venta fuerte",
}
EARNINGS_COLUMNS = {"EPS Estimate": "BPA estimado", "Reported EPS": "BPA real", "Surprise(%)": "Sorpresa (%)"}


def zigzag(p, threshold=0.15):
    """Puntos de inflexión: máximos/mínimos tras los que el precio gira más de `threshold`.

    Devuelve DataFrame con Fecha, Precio, Tipo ('Máximo'/'Mínimo') y Cambio hasta el siguiente punto.
    """
    p = p.dropna()
    pts, trend, hi, lo = [], 0, 0, 0  # trend: 1 subiendo, -1 bajando, 0 sin definir
    for i in range(1, len(p)):
        x = p.iloc[i]
        if trend >= 0 and x > p.iloc[hi]:
            hi = i
        if trend <= 0 and x < p.iloc[lo]:
            lo = i
        if trend >= 0 and x <= p.iloc[hi] * (1 - threshold):
            pts.append((p.index[hi], p.iloc[hi], "Máximo"))
            trend, lo = -1, i
        elif trend <= 0 and x >= p.iloc[lo] * (1 + threshold):
            pts.append((p.index[lo], p.iloc[lo], "Mínimo"))
            trend, hi = 1, i
    df = pd.DataFrame(pts, columns=["Fecha", "Precio", "Tipo"])
    nxt = pd.concat([df["Precio"].iloc[1:], pd.Series([p.iloc[-1]])], ignore_index=True)
    df["Cambio hasta siguiente"] = nxt.values / df["Precio"].values - 1
    return df


def biggest_moves(p, n=5, days=365):
    """Mayores subidas y bajadas diarias del último periodo."""
    r = p.pct_change().dropna()
    r = r[r.index > r.index[-1] - pd.Timedelta(days=days)]
    return r.nlargest(n), r.nsmallest(n)


def find_ceo(info):
    officers = info.get("companyOfficers") or []
    pick = next((o for o in officers if any(k in (o.get("title") or "").lower() for k in ("ceo", "chief executive"))),
                officers[0] if officers else {})
    name = re.sub(r"^(Mr|Mrs|Ms|Dr|Prof|Sir)\.?\s+", "", pick.get("name") or "").strip()  # sin tratamientos en inglés
    return (re.sub(r"\s+", " ", name) or None), pick.get("title")


EN_WORDS = {"the", "is", "of", "and", "to", "in", "what", "for", "with", "its", "it", "how", "why", "this", "are", "after"}
ES_WORDS = {"de", "la", "el", "las", "los", "y", "en", "que", "por", "del", "para", "con", "su", "sus", "se", "un", "una"}


def is_spanish(text):
    words = re.findall(r"[a-záéíóúñü]+", text.lower())
    return sum(w in ES_WORDS for w in words) >= sum(w in EN_WORDS for w in words) and any(w in ES_WORDS for w in words)


def clean_company_name(name):
    """'Banco Santander, S.A.' -> 'Banco Santander' (mejor para buscar noticias)."""
    return re.sub(r",?\s+(Inc|Corp|Corporation|S\.?A|plc|AG|N\.?V|SE|SpA|Ltd|Limited|Co|Holdings?)\.?$", "", name,
                  flags=re.I).strip()


def describe(info, name):
    """Descripción breve en español a partir de los datos de Yahoo."""
    sector = SECTORS.get(info.get("sector"))
    country = COUNTRIES.get(info.get("country"), info.get("country"))
    parts = [f"{name} es una empresa" + (f" del sector {sector.lower()}" if sector else "")
             + (f" con sede en {info['city']}, {country}" if info.get("city") and country else "") + "."]
    if info.get("fullTimeEmployees"):
        parts.append(f"Tiene {info['fullTimeEmployees']:,} empleados.".replace(",", "."))
    if info.get("website"):
        parts.append(f"Web: {info['website']}")
    return " ".join(parts)


def parse_news_rss(xml_bytes, n=10, max_days=None):
    """RSS de Google News o Bing News. Bing trae además resumen e imagen (etiquetas News:Source / News:Image)."""
    items = []
    for it in ET.fromstring(xml_bytes).iter("item"):
        f = {c.tag.split("}")[-1].lower(): (c.text or "").strip() for c in it}
        title, src = f.get("title", ""), f.get("source", "")
        if src and title.endswith(f" - {src}"):
            title = title[: -len(src) - 3]
        url = f.get("link", "")
        real = parse_qs(urlparse(url).query).get("url")  # Bing envuelve el enlace en apiclick.aspx?url=...
        when = parsedate_to_datetime(f["pubdate"]) if f.get("pubdate") else None
        if max_days and when and (datetime.now(timezone.utc) - when).days > max_days:
            continue
        if when and is_spanish(title):  # cuelan titulares en inglés aunque se pida español
            desc = f.get("description", "")
            items.append({"titulo": title, "fuente": src, "url": real[0] if real else url, "fecha": when,
                          "resumen": "" if "<" in desc else desc,  # Google solo repite el titular en HTML
                          "imagen": f.get("image", "").replace("http://", "https://", 1)})
    return sorted(items, key=lambda x: x["fecha"], reverse=True)[:n]


def spanish_news(query, n=10):
    """Noticias en español de los últimos 30 días: Bing News (con foto y resumen); si falla, Google News."""
    try:
        r = requests.get("https://www.bing.com/news/search", timeout=10, headers={"User-Agent": "Mozilla/5.0"},
                         params={"q": f"{query} bolsa", "format": "rss", "setmkt": "es-ES", "setlang": "es"})
        r.raise_for_status()
        items = parse_news_rss(r.content, n, max_days=30)
        if items:
            return items
    except Exception:
        pass
    params = {"q": f'"{query}" (bolsa OR acciones OR resultados OR inversores) when:30d',
              "hl": "es", "gl": "ES", "ceid": "ES:es"}
    r = requests.get("https://news.google.com/rss/search", params=params,
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    r.raise_for_status()
    return parse_news_rss(r.content, n)
