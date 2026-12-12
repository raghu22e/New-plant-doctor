"""Retrieval-augmented treatment advice.

1. The knowledge base (knowledge/diseases.json) is split into small passages
   (symptoms, spread, cultural / organic / chemical treatment, prevention).
2. A TF-IDF index retrieves the passages most relevant to the detected disease
   and the user's local conditions.
3. If an Anthropic credential is configured, Claude writes a treatment plan
   grounded only in those passages. Otherwise the plan is assembled directly
   from the retrieved passages, so the app works fully offline as well.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

log = logging.getLogger(__name__)

KB_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "diseases.json"
CLAUDE_MODEL = os.environ.get("PLANT_DOCTOR_MODEL", "claude-opus-5-5")


def load_kb() -> list[dict]:
    with open(KB_PATH, encoding="utf-8") as f:
        return json.load(f)


KB: list[dict] = load_kb()
KB_BY_ID: dict[str, dict] = {d["id"]: d for d in KB}


def _passages(entry: dict) -> list[dict]:
    """Split one disease entry into retrievable passages."""
    head = f"{entry['crop']} {entry['name']}"
    out = [
        {"section": "Symptoms", "text": entry["symptoms"]},
        {"section": "How it spreads", "text": f"{entry['pathogen']}. {entry['spread']}"},
        {"section": "Prevention", "text": entry["prevention"]},
    ]
    labels = {"cultural": "Field practices", "organic": "Organic treatment", "chemical": "Chemical treatment"}
    for key, label in labels.items():
        for step in entry["treatment"].get(key, []):
            out.append({"section": label, "kind": key, "text": step})
    for p in out:
        p["disease_id"] = entry["id"]
        p["title"] = head
        p["search_text"] = f"{head} {p['section']} {p['text']}"
    return out


PASSAGES: list[dict] = [p for e in KB for p in _passages(e)]
_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
_matrix = _vectorizer.fit_transform([p["search_text"] for p in PASSAGES])


def retrieve(query: str, disease_id: str | None = None, k: int = 12) -> list[dict]:
    """Return the k passages most similar to the query.

    Passages from the detected disease get a boost so the answer stays on topic,
    while passages from related diseases can still surface (e.g. other rusts).
    """
    scores = linear_kernel(_vectorizer.transform([query]), _matrix).ravel()
    ranked = []
    for i, score in enumerate(scores):
        p = PASSAGES[i]
        if disease_id and p["disease_id"] == disease_id:
            score += 1.0
        ranked.append((score, i))
    ranked.sort(reverse=True)
    return [dict(PASSAGES[i], score=round(float(s), 3)) for s, i in ranked[:k] if s > 0]


def _claude_client():
    try:
        import anthropic
    except ImportError:
        return None
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or os.environ.get("PLANT_DOCTOR_USE_CLAUDE") == "1"):
        return None
    try:
        return anthropic.Anthropic()
    except Exception:  # credentials missing or invalid
        return None


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "urgent": {"type": "array", "items": {"type": "string"}},
        "organic": {"type": "array", "items": {"type": "string"}},
        "chemical": {"type": "array", "items": {"type": "string"}},
        "prevention": {"type": "array", "items": {"type": "string"}},
        "local_note": {"type": "string"},
    },
    "required": ["summary", "urgent", "organic", "chemical", "prevention", "local_note"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are an agronomist helping a grower treat a plant disease. Use only the facts in the "
    "reference passages; do not add products or doses that are not in them. Write short, "
    "practical steps in plain language. In local_note, explain in one or two sentences how the "
    "grower's current weather affects what they should do this week; leave it empty if no "
    "weather is given."
)


def _plan_with_claude(entry: dict, passages: list[dict], local: str) -> dict | None:
    client = _claude_client()
    if client is None:
        return None
    refs = "\n".join(f"[{i + 1}] ({p['title']} / {p['section']}) {p['text']}" for i, p in enumerate(passages))
    user = (
        f"Detected disease: {entry['crop']} - {entry['name']} ({entry['pathogen']}).\n"
        f"Local conditions: {local or 'not provided'}\n\n"
        f"Reference passages:\n{refs}\n\n"
        "Return the treatment plan as JSON."
    )
    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
            extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
            extra_body={
                "fallbacks": "default",
                "output_config": {
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": PLAN_SCHEMA},
                },
            },
        )
    except Exception as exc:  # network, auth, rate limit: fall back to the offline plan
        log.warning("Claude request failed, using retrieved passages directly: %s", exc)
        return None
    if getattr(response, "stop_reason", None) == "refusal":
        return None
    text = "".join(getattr(b, "text", "") for b in response.content if getattr(b, "type", "") == "text")
    try:
        plan = json.loads(text)
    except ValueError:
        return None
    plan["generated_by"] = "claude"
    return plan


def _weather_note(entry: dict, now: dict | None) -> str:
    """Say whether current weather favours the disease, using its known needs."""
    cond = entry.get("conditions")
    if not cond or not now or now.get("temp") is None:
        return ""
    t, h = now["temp"], now.get("humidity") or 0
    base = f"Right now it is {t:.0f} °C with {h:.0f}% humidity. "
    if not (cond["temp_min"] <= t <= cond["temp_max"]):
        return base + (f"That is outside the {cond['temp_min']}–{cond['temp_max']} °C range this disease "
                       f"needs, so spread should be slow today. Use the dry spell to prune and clean up.")
    if h < cond["humidity_min"]:
        return base + (f"Temperatures suit it, but the air is drier than the {cond['humidity_min']}% it needs. "
                       f"Spray before the next humid or rainy day rather than after it.")
    return base + ("These conditions favour spread. Act today: remove infected leaves and apply "
                   "a protectant before leaves get wet again.")


def _plan_from_passages(entry: dict, passages: list[dict], local: str) -> dict:
    own = [p for p in passages if p["disease_id"] == entry["id"]]

    def pick(kind):
        return [p["text"] for p in own if p.get("kind") == kind]

    healthy = entry["conditions"] is None
    summary = (
        f"No disease detected on this {entry['crop'].lower()} leaf. Keep up routine care."
        if healthy else
        f"{entry['name']} is caused by {entry['pathogen']}. {entry['spread']}"
    )
    return {
        "summary": summary,
        "urgent": pick("cultural"),
        "organic": pick("organic"),
        "chemical": pick("chemical"),
        "prevention": [entry["prevention"]],
        "local_note": local,
        "generated_by": "knowledge-base",
    }


def treatment_plan(disease_id: str, weather_now: dict | None = None) -> dict:
    """Retrieve passages for a disease and turn them into a treatment plan."""
    entry = KB_BY_ID[disease_id]
    local = ""
    if weather_now and weather_now.get("temp") is not None:
        local = (f"Currently {weather_now['temp']:.0f} °C with {weather_now.get('humidity', 0):.0f}% humidity"
                 f" and {weather_now.get('rain_mm') or 0:.1f} mm rain.")
    query = f"{entry['crop']} {entry['name']} treatment control fungicide prevention {local}"
    passages = retrieve(query, disease_id=disease_id)
    plan = (_plan_with_claude(entry, passages, local)
            or _plan_from_passages(entry, passages, _weather_note(entry, weather_now)))
    plan["sources"] = passages[:6]
    plan["entry"] = entry
    return plan
