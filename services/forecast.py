"""Predict which diseases are likely to show up near the user in the coming week.

Each disease in the knowledge base lists the weather it needs (temperature range,
minimum humidity, rain for spore splash). We score every day of the 7-day forecast
for the user's location against those needs, add a seasonal adjustment, and rank.
"""
from __future__ import annotations

from datetime import date

from .rag import KB


def current_seasons(lat: float, today: date | None = None) -> set[str]:
    today = today or date.today()
    m = today.month
    if abs(lat) < 23.5:  # tropics: wet/dry seasons rather than four seasons
        seasons = {"monsoon", "kharif", "summer"} if 6 <= m <= 10 else {"winter (tropics)", "winter (subtropics)", "spring"}
        return seasons
    if lat < 0:  # southern hemisphere: shift by six months
        m = (m + 5) % 12 + 1
    if m in (3, 4):
        return {"spring"}
    if m == 5:
        return {"spring", "late spring", "early summer"}
    if m in (6, 7, 8):
        return {"summer", "early summer", "late spring"} if m == 6 else {"summer"}
    if m in (9, 10, 11):
        return {"autumn"}
    return {"winter", "winter (subtropics)"}


# Crops with no leaves (deciduous) or not grown outdoors during a temperate winter.
DORMANT_IN_WINTER = {"Apple", "Cherry", "Grape", "Blueberry", "Tomato", "Potato",
                     "Corn", "Cucurbits", "Pepper", "Rice"}


def _day_score(cond: dict, day: dict) -> float:
    """0..1 suitability of one forecast day for a disease."""
    t = day.get("tmean")
    h = day.get("humidity")
    if t is None or h is None:
        return 0.0
    lo, hi = cond["temp_min"], cond["temp_max"]
    if lo <= t <= hi:
        temp = 1.0
    else:
        gap = lo - t if t < lo else t - hi
        temp = max(0.0, 1 - gap / 5)  # fades out within 5 °C of the range

    hmin = cond["humidity_min"]
    hum = 1.0 if h >= hmin else max(0.0, 1 - (hmin - h) / 20)

    need_rain = cond["rain_mm"]
    if need_rain <= 0:
        wet = 1.0  # powdery mildews do not need rain
    else:
        wet = min(1.0, (day.get("rain_mm") or 0) / need_rain)
        wet = max(wet, (day.get("rain_prob") or 0) / 100 * 0.8)
        wet = max(wet, 0.35 if h >= 90 else 0.0)  # heavy dew

    return temp * hum * wet


def level(score: float) -> str:
    if score >= 0.6:
        return "high"
    if score >= 0.3:
        return "moderate"
    return "low"


def upcoming_risks(weather: dict | None, lat: float, focus_crop: str | None = None, limit: int = 6) -> list[dict]:
    if not weather or not weather.get("days"):
        return []
    seasons = current_seasons(lat)
    results = []
    for entry in KB:
        cond = entry.get("conditions")
        if not cond:
            continue
        days = []
        for d in weather["days"]:
            s = _day_score(cond, d)
            days.append({"date": d["date"], "score": round(s, 2), "level": level(s)})
        peak = max(d["score"] for d in days)
        avg = sum(d["score"] for d in days) / len(days)
        in_season = bool(seasons.intersection(entry.get("season", [])))
        overall = 0.6 * peak + 0.4 * avg + (0.1 if in_season else -0.1)
        overall = max(0.0, min(1.0, overall))
        risky_days = [d for d in days if d["level"] != "low"]
        reason = _explain(entry, cond, weather["days"], risky_days, in_season)
        if "winter" in seasons and abs(lat) >= 23.5 and entry["crop"] in DORMANT_IN_WINTER:
            # Weather may suit the fungus, but there are no leaves for it to infect.
            overall = min(overall, 0.2)
            days = [dict(d, level="low") for d in days]
            reason = (f"{entry['crop']} plants are dormant or out of the field in winter here, "
                      f"so there is little to infect. Clear fallen leaves and debris now to reduce spring infections.")
        results.append({
            "id": entry["id"],
            "crop": entry["crop"],
            "name": entry["name"],
            "score": round(overall, 2),
            "level": level(overall),
            "days": days,
            "in_season": in_season,
            "reason": reason,
            "prevention": entry["prevention"],
            "same_crop": focus_crop is not None and entry["crop"].lower() == focus_crop.lower(),
        })
    results.sort(key=lambda r: (r["same_crop"] and r["score"] >= 0.3, r["score"]), reverse=True)
    return results[:limit]


def _explain(entry, cond, wx_days, risky_days, in_season) -> str:
    if risky_days:
        first = risky_days[0]["date"]
        weekday = date.fromisoformat(first).strftime("%A")
        msg = (f"Favourable weather from {weekday}: it needs {cond['temp_min']}–{cond['temp_max']} °C "
               f"and {cond['humidity_min']}%+ humidity")
        msg += " (no rain needed)." if cond["rain_mm"] <= 0 else " with wet leaves."
    else:
        temps = [d["tmean"] for d in wx_days if d.get("tmean") is not None]
        avg_t = sum(temps) / len(temps) if temps else 0
        if avg_t < cond["temp_min"]:
            msg = "Too cool this week for it to spread."
        elif avg_t > cond["temp_max"]:
            msg = "Too hot this week for it to spread."
        else:
            msg = "Air is too dry this week for infection."
    if in_season:
        msg += " This is its usual season."
    return msg
