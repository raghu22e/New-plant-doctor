"""Location-aware data from the internet: place name, weather forecast, local news.

All three sources are free and need no API key:
  - OpenStreetMap Nominatim  (reverse geocoding)
  - Open-Meteo               (current weather + 7-day forecast)
  - Google News RSS          (recent plant-disease reports for the region)
"""
from __future__ import annotations

import datetime
import re
import time
try:  # hardened XML parser if available
    import defusedxml.ElementTree as ET
except ImportError:  # pragma: no cover
    import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import requests

try:  # use the operating system's certificate store (fixes SSL errors behind
    import truststore  # corporate proxies / antivirus that re-sign HTTPS)
    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass

USER_AGENT = "PlantDoctor/1.0 (plant disease field assistant)"
TIMEOUT = 8

_cache: dict[str, tuple[float, object]] = {}
CACHE_SECONDS = 30 * 60


def _cached(key, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    value = fn()
    _cache[key] = (time.time(), value)
    return value


def reverse_geocode(lat: float, lon: float) -> dict:
    """Return {'place', 'region', 'country', 'country_code'} for a coordinate."""

    def fetch():
        try:
            r = requests.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 10},
                headers={"User-Agent": USER_AGENT},
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            addr = r.json().get("address", {})
        except (requests.RequestException, ValueError):
            addr = {}
        place = (addr.get("city") or addr.get("town") or addr.get("village")
                 or addr.get("county") or addr.get("state_district") or "")
        region = addr.get("state") or addr.get("region") or ""
        country = addr.get("country") or ""
        return {
            "place": place,
            "region": region,
            "country": country,
            "country_code": (addr.get("country_code") or "").upper(),
        }

    return _cached(f"geo:{lat:.2f},{lon:.2f}", fetch)


def weather(lat: float, lon: float) -> dict | None:
    """Current conditions and a 7-day daily forecast from Open-Meteo."""

    def fetch():
        try:
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code",
                    "daily": ",".join([
                        "temperature_2m_max", "temperature_2m_min",
                        "relative_humidity_2m_mean", "precipitation_sum",
                        "precipitation_probability_max",
                    ]),
                    "forecast_days": 7,
                    "timezone": "auto",
                },
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            data = r.json()
        except (requests.RequestException, ValueError):
            return None

        d = data.get("daily", {})
        days = []
        for i, date in enumerate(d.get("time", [])):
            tmax = d["temperature_2m_max"][i]
            tmin = d["temperature_2m_min"][i]
            dt = datetime.date.fromisoformat(date)
            days.append({
                "date": date,
                "weekday": dt.strftime("%a"),
                "short": f"{dt.day} {dt.strftime('%b')}",
                "tmax": tmax,
                "tmin": tmin,
                "tmean": round((tmax + tmin) / 2, 1) if tmax is not None and tmin is not None else None,
                "humidity": d.get("relative_humidity_2m_mean", [None] * 7)[i],
                "rain_mm": d.get("precipitation_sum", [0] * 7)[i] or 0,
                "rain_prob": d.get("precipitation_probability_max", [0] * 7)[i] or 0,
            })
        cur = data.get("current", {})
        return {
            "current": {
                "temp": cur.get("temperature_2m"),
                "humidity": cur.get("relative_humidity_2m"),
                "rain_mm": cur.get("precipitation"),
            },
            "days": days,
        }

    return _cached(f"wx:{lat:.2f},{lon:.2f}", fetch)


_DISEASE_RE = re.compile(r"\b(blights?|rusts?|mildews?|rots?|scabs?|wilts?|fungal|fungus|pests?|"
                         r"diseases?|infestations?|outbreaks?|cankers?|blast|leaf spots?)\b", re.I)
_PLANT_RE = re.compile(r"\b(crops?|plants?|farms?|farmers?|orchards?|harvests?|leaf|leaves|"
                       r"agricultur\w*|fields?|fruits?|seeds?|yields?|paddy|kharif|rabi)\b", re.I)
_HUMAN_RE = re.compile(r"\b(virus|patients?|hospitals?|covid|dengue|nipah|malaria|bird flu|cattle|"
                       r"poultry|vaccine|deaths?)\b", re.I)


def _is_crop_disease(title: str, crops: list[str]) -> bool:
    """Keep only headlines about plant disease (not human/animal health)."""
    if _HUMAN_RE.search(title):
        return False
    has_crop = any(re.search(rf"\b{re.escape(c)}", title, re.I) for c in crops)
    return bool(_DISEASE_RE.search(title)) and (has_crop or bool(_PLANT_RE.search(title)))


def regional_news(crops: list[str], region: str, country: str, limit: int = 5) -> list[dict]:
    """Recent news headlines about plant disease near the user (Google News RSS)."""
    area = region or country
    if not area:
        return []
    crop_terms = " OR ".join(sorted(set(crops))[:4]) or "crop"
    query = f'({crop_terms}) (disease OR blight OR rust OR mildew OR outbreak) "{area}" when:60d'

    def fetch():
        try:
            r = requests.get(
                f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en",
                headers={"User-Agent": USER_AGENT},
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            root = ET.fromstring(r.content)
        except (requests.RequestException, ET.ParseError):
            return []
        items = []
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            source = (item.findtext("source") or "").strip()
            date = (item.findtext("pubDate") or "")[:16]
            if title and link and _is_crop_disease(title, crops):
                items.append({"title": title, "link": link, "source": source, "date": date})
            if len(items) >= limit:
                break
        return items

    return _cached(f"news:{query}", fetch)
