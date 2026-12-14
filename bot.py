"""magicpin Vera challenge bot.

Stateful FastAPI service: context store, proactive ticks, and multi-turn replies.
Gemini 2.5 Flash (temperature 0) composes when it is available; a grounded
fallback always is.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

app = FastAPI()
START = time.time()
LOCK = threading.Lock()
EXECUTOR = ThreadPoolExecutor(max_workers=4)

MODEL_NAME = "gemini-2.5-flash"
VALID_SCOPES = ("category", "merchant", "customer", "trigger")
MAX_ACTIONS = 20
TICK_LLM_BUDGET_S = 12.0
TICK_LLM_TIMEOUT_S = 6.0
REPLY_LLM_TIMEOUT_S = 8.0

TEAM_NAME = os.environ.get("TEAM_NAME", "Vera Build")
TEAM_MEMBERS = [part.strip() for part in os.environ.get("TEAM_MEMBERS", "Candidate").split(",") if part.strip()]
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "candidate@example.com")
BOT_VERSION = os.environ.get("BOT_VERSION", "1.0.0")
SUBMITTED_AT = os.environ.get("SUBMITTED_AT", "2026-04-26T08:00:00Z")

contexts: dict[tuple[str, str], dict] = {}
conversations: dict[str, dict] = {}
merchant_auto_reply_counts: dict[str, int] = {}
sent_suppression_keys: set[str] = set()
opted_out_merchants: set[str] = set()
compose_cache: dict[str, dict] = {}

_genai_client: Any = None
_genai_guard = threading.Lock()

# Higher weight wins. Compliance first, then performance and recall, then
# research and planning, then curious-ask and milestones.
KIND_WEIGHT = {
    "regulation_change": 50,
    "supply_alert": 50,
    "compliance": 50,
    "perf_dip": 40,
    "perf_spike": 40,
    "seasonal_perf_dip": 40,
    "renewal_due": 40,
    "recall_due": 40,
    "appointment_tomorrow": 40,
    "chronic_refill_due": 40,
    "customer_lapsed_hard": 30,
    "customer_lapsed_soft": 30,
    "winback_eligible": 30,
    "trial_followup": 30,
    "wedding_package_followup": 30,
    "research_digest": 20,
    "festival_upcoming": 20,
    "active_planning_intent": 20,
    "category_trend_movement": 20,
    "competitor_opened": 20,
    "review_theme_emerged": 20,
    "ipl_match_today": 20,
    "local_news_event": 20,
    "weather_heatwave": 20,
    "curious_ask_due": 10,
    "milestone_reached": 10,
    "dormant_with_vera": 10,
    "scheduled_recurring": 10,
}

BINARY_KINDS = {
    "renewal_due",
    "regulation_change",
    "supply_alert",
    "compliance",
    "perf_dip",
    "seasonal_perf_dip",
    "winback_eligible",
    "customer_lapsed_hard",
    "customer_lapsed_soft",
    "trial_followup",
    "appointment_tomorrow",
    "chronic_refill_due",
    "recall_due",
    "active_planning_intent",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

AUTO_PATTERNS = (
    "thank you for contacting",
    "thanks for contacting",
    "our team will respond",
    "automated assistant",
)
HOSTILE_PATTERNS = (
    "stop messaging",
    "stop sending",
    "not interested",
    "don't message",
    "do not message",
    "dont message",
    "unsubscribe",
    "spam",
    "useless",
    "bothering me",
    "leave me alone",
    "idiot",
    "stupid",
    "shut up",
    "get lost",
)
OFFTOPIC_PATTERNS = ("gst", "tax filing", "income tax", "loan")
QUALIFYING_PATTERNS = ("would you", "do you", "can you tell", "what if", "how about")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def norm_text(text: str) -> str:
    return text.lower().replace("\u2019", "'").replace("`", "'")


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def join_parts(*parts: str) -> str:
    return squash(" ".join(part.strip() for part in parts if part and part.strip()))


def api_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


def new_conversation(trigger_id: str | None = None) -> dict:
    return {
        "turns": [],
        "auto_reply_count": 0,
        "mode": "pitch",
        "trigger_id": trigger_id,
        "last_bodies": [],
        "merchant_id": None,
        "customer_id": None,
    }


def snapshot_state() -> tuple[dict, set, set, set]:
    with LOCK:
        ctx = {key: {"version": rec["version"], "payload": rec["payload"]} for key, rec in contexts.items()}
        return ctx, set(sent_suppression_keys), set(opted_out_merchants), set(conversations)


def cache_get(key: str) -> dict | None:
    with LOCK:
        hit = compose_cache.get(key)
        return copy.deepcopy(hit) if hit else None


def cache_put(key: str, value: dict) -> None:
    with LOCK:
        compose_cache[key] = copy.deepcopy(value)


def context_counts() -> dict[str, int]:
    counts = {scope: 0 for scope in VALID_SCOPES}
    with LOCK:
        for scope, _context_id in contexts:
            if scope in counts:
                counts[scope] += 1
    return counts


def stored_payload(ctx: dict, scope: str, context_id: str | None) -> dict | None:
    if not context_id:
        return None
    rec = ctx.get((scope, context_id))
    if not rec:
        return None
    return rec.get("payload")


def stored_version(ctx: dict, scope: str, context_id: str | None) -> int | None:
    if not context_id:
        return None
    rec = ctx.get((scope, context_id))
    if not rec:
        return None
    return rec.get("version")


def is_customer_facing(trigger: dict) -> bool:
    return trigger.get("scope") == "customer" or bool(trigger.get("customer_id"))


def rank_key(trigger: dict) -> tuple:
    try:
        urgency = int(trigger.get("urgency") or 0)
    except (TypeError, ValueError):
        urgency = 0
    kind = str(trigger.get("kind") or "")
    trigger_id = str(trigger.get("id") or trigger.get("_lookup_id") or "")
    return (urgency, KIND_WEIGHT.get(kind, 15), trigger_id)


def select_triggers(now: datetime | None, available: list[str], ctx: dict, sent: set, opted_out: set, open_convs: set) -> list[dict]:
    best_by_suppression: dict[str, dict] = {}
    for trigger_id in available:
        rec = ctx.get(("trigger", trigger_id))
        if not rec:
            continue
        trigger = copy.deepcopy(rec["payload"])
        if not isinstance(trigger, dict):
            continue
        trigger["_lookup_id"] = trigger_id
        if not trigger.get("id"):
            trigger["id"] = trigger_id
        merchant_id = trigger.get("merchant_id")
        if not merchant_id or ("merchant", merchant_id) not in ctx:
            continue
        if merchant_id in opted_out:
            continue
        if f"conv_{merchant_id}_{trigger.get('id')}" in open_convs:
            continue
        expires = parse_dt(trigger.get("expires_at"))
        if now is not None and expires is not None and expires <= now:
            continue
        suppression = trigger.get("suppression_key") or ""
        if suppression and suppression in sent:
            continue
        if is_customer_facing(trigger):
            customer_id = trigger.get("customer_id")
            if not customer_id or ("customer", customer_id) not in ctx:
                continue
        dedupe_key = suppression or f"__id:{trigger_id}"
        current = best_by_suppression.get(dedupe_key)
        if current is None or rank_key(trigger) > rank_key(current):
            best_by_suppression[dedupe_key] = trigger

    merchant_best: dict[str, dict] = {}
    customer_best: dict[tuple[str, str], dict] = {}
    for trigger in best_by_suppression.values():
        merchant_id = trigger["merchant_id"]
        if is_customer_facing(trigger):
            group = (merchant_id, trigger.get("customer_id"))
            current = customer_best.get(group)
            if current is None or rank_key(trigger) > rank_key(current):
                customer_best[group] = trigger
        else:
            current = merchant_best.get(merchant_id)
            if current is None or rank_key(trigger) > rank_key(current):
                merchant_best[merchant_id] = trigger

    winners = list(merchant_best.values()) + list(customer_best.values())
    winners.sort(key=rank_key, reverse=True)
    return winners[:MAX_ACTIONS]


def owner_name(merchant: dict | None) -> str:
    identity = (merchant or {}).get("identity") or {}
    return identity.get("owner_first_name") or identity.get("name") or "there"


def business_name(merchant: dict | None) -> str:
    return ((merchant or {}).get("identity") or {}).get("name") or ""


def locality_name(merchant: dict | None) -> str:
    return ((merchant or {}).get("identity") or {}).get("locality") or ""


def active_offers(merchant: dict | None) -> list[str]:
    titles = []
    for offer in (merchant or {}).get("offers") or []:
        if isinstance(offer, dict) and offer.get("status") == "active" and offer.get("title"):
            titles.append(str(offer["title"]))
    return titles


def digest_item(category: dict | None, trigger: dict | None) -> dict | None:
    payload = (trigger or {}).get("payload") or {}
    top_id = payload.get("top_item_id")
    if not top_id:
        return None
    for item in (category or {}).get("digest") or []:
        if isinstance(item, dict) and item.get("id") == top_id:
            return item
    return None


def mentions_hindi(value: Any) -> bool:
    text = str(value or "").lower()
    return bool(re.search(r"\bhi\b", text) or "hindi" in text or "hinglish" in text)


def customer_wants_hindi(customer: dict | None) -> bool:
    if not customer:
        return False
    pref = ((customer.get("identity") or {}).get("language_pref")) or ""
    return mentions_hindi(pref)


def slot_labels(payload: dict) -> list[str]:
    raw = payload.get("available_slots") or payload.get("next_session_options") or []
    labels = []
    if not isinstance(raw, list):
        return labels
    for slot in raw:
        if isinstance(slot, dict) and slot.get("label"):
            labels.append(str(slot["label"]))
        elif isinstance(slot, str) and slot.strip():
            labels.append(slot.strip())
    return labels


def format_delta(value: Any) -> tuple[str, str] | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    percent = value * 100 if abs(value) <= 1 else value
    direction = "down" if percent < 0 else "up"
    return f"{abs(percent):.0f}%", direction


def default_cta(trigger: dict, customer_facing: bool) -> str:
    payload = trigger.get("payload") or {}
    if customer_facing and slot_labels(payload):
        return "multi_choice_slot"
    if (trigger.get("kind") or "") in BINARY_KINDS:
        return "binary_yes_no"
    return "open_ended"


def taboo_phrases(category: dict | None) -> list[str]:
    voice = (category or {}).get("voice") or {}
    raw = voice.get("vocab_taboo") or voice.get("taboos") or []
    phrases = []
    for item in raw:
        if not isinstance(item, str):
            continue
        core = item.split("(")[0].strip()
        if core:
            phrases.append(core)
    return phrases


def has_url(text: str) -> bool:
    return bool(URL_RE.search(text or ""))


def has_taboo(text: str, category: dict | None) -> bool:
    lowered = (text or "").lower()
    return any(phrase.lower() in lowered for phrase in taboo_phrases(category))


def strip_urls(text: str) -> str:
    return squash(URL_RE.sub(" ", text or ""))


def strip_taboos(text: str, category: dict | None) -> str:
    cleaned = text or ""
    for phrase in taboo_phrases(category):
        cleaned = re.sub(re.escape(phrase), " ", cleaned, flags=re.IGNORECASE)
    return squash(cleaned)


def short_grounded(merchant: dict | None, trigger: dict | None) -> str:
    name = owner_name(merchant)
    kind = str((trigger or {}).get("kind") or "update").replace("_", " ")
    return f"{name}, a {kind} update is ready. Reply YES and I will draft it, or STOP."


def clean_body(text: str, category: dict | None, merchant: dict | None, trigger: dict | None) -> str:
    cleaned = strip_taboos(strip_urls(text), category)
    if not cleaned or has_url(cleaned) or has_taboo(cleaned, category):
        cleaned = strip_taboos(strip_urls(short_grounded(merchant, trigger)), category)
    return cleaned or short_grounded(merchant, trigger)


def scalar_facts(payload: dict, limit: int = 3) -> tuple[list[str], list[str]]:
    facts = []
    used = []
    skip = {"category", "top_item_id"}
    for key, value in payload.items():
        if key in skip or isinstance(value, bool):
            continue
        if isinstance(value, (str, int, float)) and str(value).strip():
            shown = str(value).strip()
            if len(shown) > 140:
                shown = shown[:137] + "..."
            facts.append(f"{key.replace('_', ' ')} {shown}")
            used.append(f"payload.{key}")
        if len(facts) >= limit:
            break
    return facts, used


def grounded_fallback(category: dict | None, merchant: dict | None, trigger: dict, customer: dict | None) -> dict:
    kind = str(trigger.get("kind") or "update")
    payload = trigger.get("payload") or {}
    if not isinstance(payload, dict):
        payload = {}
    name = owner_name(merchant)
    biz = business_name(merchant)
    locality = locality_name(merchant)
    offers = active_offers(merchant)
    item = digest_item(category, trigger)
    customer_facing = is_customer_facing(trigger)
    cta = default_cta(trigger, customer_facing)
    hindi = customer_wants_hindi(customer)
    cust_name = ((customer or {}).get("identity") or {}).get("name") or "there"
    used: list[str] = []
    body = ""

    if kind in ("research_digest", "regulation_change", "compliance") and item:
        title = str(item.get("title") or "").strip()
        source = str(item.get("source") or "").strip()
        used.append("digest.title")
        lead = title or kind.replace("_", " ")
        if source:
            used.append("digest.source")
            lead = f"{lead} — {source}"
        extra = ""
        if item.get("trial_n"):
            extra += f" Trial size {item['trial_n']}."
            used.append("digest.trial_n")
        cohort = ((merchant or {}).get("customer_aggregate") or {}).get("high_risk_adult_count")
        segment = str(item.get("patient_segment") or "")
        if cohort and "high_risk" in segment:
            extra += f" This lines up with your {cohort} high-risk adult patients."
            used.append("customer_aggregate.high_risk_adult_count")
        deadline = payload.get("deadline_iso")
        if deadline:
            extra += f" Deadline {deadline}."
            used.append("payload.deadline_iso")
        if kind == "research_digest":
            ask = "Want me to pull the abstract and draft a patient note you can share?"
            cta = "open_ended"
        else:
            ask = "Reply YES and I will draft the checklist, or STOP."
            cta = "binary_yes_no"
        body = join_parts(f"{name}, {lead}.", extra, ask)
    elif kind in ("perf_dip", "perf_spike", "seasonal_perf_dip"):
        metric = payload.get("metric") or "views"
        used.append("payload.metric")
        delta = format_delta(payload.get("delta_pct"))
        window = payload.get("window") or "7d"
        if delta:
            amount, direction = delta
            detail = f"your {metric} is {direction} {amount} over {window}"
            used.append("payload.delta_pct")
        else:
            perf = (merchant or {}).get("performance") or {}
            if metric in perf:
                detail = f"your {metric} is {perf[metric]} over {perf.get('window_days', 30)} days"
                used.append(f"performance.{metric}")
            else:
                detail = f"a {metric} change is on file"
        seasonal = ""
        if kind == "seasonal_perf_dip" and payload.get("season_note"):
            seasonal = f"Season note: {str(payload['season_note']).replace('_', ' ')}."
            used.append("payload.season_note")
        if kind == "perf_spike":
            ask = "Want me to draft a post while this spike is still fresh?"
            cta = "open_ended"
        else:
            ask = "Reply YES and I will draft the next step, or STOP."
            cta = "binary_yes_no"
        body = join_parts(f"{name}, {detail}.", seasonal, ask)
    elif kind == "renewal_due":
        days = payload.get("days_remaining")
        if days is None:
            days = ((merchant or {}).get("subscription") or {}).get("days_remaining")
            if days is not None:
                used.append("subscription.days_remaining")
        else:
            used.append("payload.days_remaining")
        plan = payload.get("plan") or ((merchant or {}).get("subscription") or {}).get("plan")
        if payload.get("plan"):
            used.append("payload.plan")
        elif plan:
            used.append("subscription.plan")
        day_bit = f"{days} days left" if days is not None else "renewal is due"
        plan_bit = f" on {plan}" if plan else ""
        offer_bit = ""
        if offers:
            offer_bit = f"Active offer: {offers[0]}."
            used.append("offers.title")
        body = join_parts(f"{name}, {day_bit}{plan_bit}.", offer_bit, "Reply YES to renew, or STOP.")
        cta = "binary_yes_no"
    elif kind == "curious_ask_due":
        where = f" at {biz}" if biz else ""
        if biz:
            used.append("identity.name")
        body = (
            f"Hi {name}! Quick check — which service was asked for most this week{where}? "
            "I will turn your answer into a Google post. Takes 5 min."
        )
        cta = "open_ended"
    elif kind == "recall_due" and customer:
        used.append("customer.identity.name")
        last = ((customer.get("relationship") or {}).get("last_visit")) or payload.get("last_service_date")
        last_bit = ""
        if last:
            last_bit = f"Last visit {last}."
            used.append("relationship.last_visit" if (customer.get("relationship") or {}).get("last_visit") else "payload.last_service_date")
        service = str(payload.get("service_due") or "recall").replace("_", " ")
        if payload.get("service_due"):
            used.append("payload.service_due")
        slots = slot_labels(payload)
        slot_bit = ""
        if slots:
            slot_bit = "Slots: " + " or ".join(slots) + "."
            used.append("payload.available_slots")
            cta = "multi_choice_slot"
        offer_bit = ""
        if offers:
            offer_bit = offers[0] + "."
            used.append("offers.title")
        mix = " Aapke liye yeh slot ready hai." if hindi else ""
        ask = "Reply with the slot that works." if slots else "Reply YES to hold a time, or STOP."
        where = biz or "the clinic"
        body = join_parts(f"Hi {cust_name}, {where} here.", last_bit, f"Your {service} is due.", slot_bit, offer_bit, mix, ask)
    elif kind in ("customer_lapsed_hard", "customer_lapsed_soft") and customer:
        used.append("customer.identity.name")
        bits = [f"Hi {cust_name}, {name} from {biz or 'us'} here."]
        days = payload.get("days_since_last_visit")
        if days is not None:
            bits.append(f"It has been {days} days.")
            used.append("payload.days_since_last_visit")
        focus = payload.get("previous_focus")
        if focus:
            bits.append(f"Earlier focus on file: {str(focus).replace('_', ' ')}.")
            used.append("payload.previous_focus")
        if offers:
            bits.append(f"Active offer: {offers[0]}.")
            used.append("offers.title")
        if hindi:
            bits.append("Koi pressure nahi.")
        bits.append("Reply YES for one no-commitment slot, or STOP.")
        body = join_parts(*bits)
        cta = "binary_yes_no"
    elif kind == "winback_eligible" and not customer:
        bits = [f"{name}, a win-back window is open for {biz or 'your business'}."]
        if payload.get("days_since_expiry") is not None:
            bits.append(f"{payload['days_since_expiry']} days since expiry.")
            used.append("payload.days_since_expiry")
        delta = format_delta(payload.get("perf_dip_pct"))
        if delta:
            amount, direction = delta
            bits.append(f"Performance is {direction} {amount}.")
            used.append("payload.perf_dip_pct")
        if payload.get("lapsed_customers_added_since_expiry") is not None:
            bits.append(f"Lapsed customers added: {payload['lapsed_customers_added_since_expiry']}.")
            used.append("payload.lapsed_customers_added_since_expiry")
        bits.append("Reply YES and I will draft the win-back note, or STOP.")
        body = join_parts(*bits)
        cta = "binary_yes_no"
    elif kind == "ipl_match_today":
        match = payload.get("match") or "the match"
        venue = payload.get("venue") or locality or "your city"
        if payload.get("match"):
            used.append("payload.match")
        if payload.get("venue"):
            used.append("payload.venue")
        when = f" at {payload['match_time_iso']}" if payload.get("match_time_iso") else ""
        if payload.get("match_time_iso"):
            used.append("payload.match_time_iso")
        week = ""
        if "is_weeknight" in payload:
            week = "It is a weeknight." if payload.get("is_weeknight") else "It is not a weeknight."
            used.append("payload.is_weeknight")
        offer_bit = ""
        if offers:
            offer_bit = f"Your active offer {offers[0]} can carry a delivery-only push."
            used.append("offers.title")
        body = join_parts(f"Quick heads-up {name} — {match} at {venue}{when}.", week, offer_bit, "Want me to draft the banner?")
        cta = "open_ended"
    elif kind == "active_planning_intent":
        topic = str(payload.get("intent_topic") or "the plan").replace("_", " ")
        if payload.get("intent_topic"):
            used.append("payload.intent_topic")
        offer_bit = ""
        if offers:
            offer_bit = f"I will anchor it on your active offer {offers[0]}."
            used.append("offers.title")
        body = join_parts(f"{name}, drafting {topic} now.", offer_bit, "Reply YES and I will send the draft, or STOP.")
        cta = "binary_yes_no"
    elif kind == "milestone_reached":
        metric = str(payload.get("metric") or "the metric").replace("_", " ")
        used.append("payload.metric")
        value = payload.get("value_now")
        milestone = payload.get("milestone_value")
        value_bit = f" is at {value}" if value is not None else ""
        if value is not None:
            used.append("payload.value_now")
        mile_bit = f", closing on {milestone}" if milestone is not None else ""
        if milestone is not None:
            used.append("payload.milestone_value")
        body = join_parts(f"{name}, {metric}{value_bit}{mile_bit}.", "Want me to draft a short thank-you post?")
        cta = "open_ended"
    elif kind == "review_theme_emerged":
        theme = str(payload.get("theme") or "a theme").replace("_", " ")
        used.append("payload.theme")
        count_bit = ""
        if payload.get("occurrences_30d") is not None:
            count_bit = f" ({payload['occurrences_30d']} mentions in 30 days)"
            used.append("payload.occurrences_30d")
        quote_bit = ""
        if payload.get("common_quote"):
            quote_bit = f' Quote on file: "{payload["common_quote"]}".'
            used.append("payload.common_quote")
        body = join_parts(f"{name}, recent reviews mention {theme}{count_bit}.", quote_bit, "Want me to draft a reply you can post?")
        cta = "open_ended"
    elif kind == "festival_upcoming":
        festival = payload.get("festival") or "a festival"
        if payload.get("festival"):
            used.append("payload.festival")
        when = ""
        if payload.get("date"):
            when += f" on {payload['date']}"
            used.append("payload.date")
        if payload.get("days_until") is not None:
            when += f" ({payload['days_until']} days)"
            used.append("payload.days_until")
        offer_bit = ""
        if offers:
            offer_bit = f"Your active offer {offers[0]} can anchor the post."
            used.append("offers.title")
        place = f" in {locality}" if locality else ""
        if locality:
            used.append("identity.locality")
        body = join_parts(f"{name}, {festival} is coming{when}{place}.", offer_bit, "Want me to draft the post?")
        cta = "open_ended"
    elif kind in ("wedding_package_followup", "trial_followup") and customer:
        used.append("customer.identity.name")
        bits = [f"Hi {cust_name}, {name} from {biz or 'us'} here."]
        if payload.get("days_to_wedding") is not None:
            bits.append(f"{payload['days_to_wedding']} days to the wedding.")
            used.append("payload.days_to_wedding")
        elif payload.get("wedding_date"):
            bits.append(f"Wedding date {payload['wedding_date']}.")
            used.append("payload.wedding_date")
        if payload.get("trial_date"):
            bits.append(f"Trial date on file: {payload['trial_date']}.")
            used.append("payload.trial_date")
        slots = slot_labels(payload)
        if slots:
            bits.append("Next option: " + " or ".join(slots) + ".")
            used.append("payload.slots")
            cta = "multi_choice_slot"
        if offers:
            bits.append(offers[0] + ".")
            used.append("offers.title")
        bits.append("Reply YES to hold it, or tell us another time.")
        body = join_parts(*bits)
    elif kind == "chronic_refill_due" and customer:
        used.append("customer.identity.name")
        place = f"{biz} {locality}".strip() or "the pharmacy"
        opener = f"Namaste — {place} yahan." if hindi else f"Hello from {place}."
        due = payload.get("due_date") or payload.get("run_out")
        due_bit = f" on {due}" if due else ""
        if due:
            used.append("payload.due_date" if payload.get("due_date") else "payload.run_out")
        meds = payload.get("medicines") or payload.get("items")
        med_bit = ""
        if isinstance(meds, list) and meds:
            med_bit = "Medicines on file: " + ", ".join(str(med) for med in meds) + "."
            used.append("payload.medicines")
        elif isinstance(meds, str) and meds.strip():
            med_bit = f"Medicines on file: {meds}."
            used.append("payload.medicines")
        offer_bit = ""
        if offers:
            offer_bit = offers[0] + "."
            used.append("offers.title")
        body = join_parts(opener, f"{cust_name}, a refill is due{due_bit}.", med_bit, offer_bit, "Reply CONFIRM to proceed, or say if the dose changed.")
        cta = "binary_yes_no"
    elif kind == "appointment_tomorrow":
        when = payload.get("appointment_time") or payload.get("when") or payload.get("label")
        when_bit = f" Time on file: {when}." if when else ""
        if when:
            used.append("payload.appointment_time")
        who = f" for {cust_name}" if customer else ""
        if customer:
            used.append("customer.identity.name")
        body = join_parts(f"{name}, an appointment is due tomorrow{who}.", when_bit, "Reply YES and I will send the reminder, or STOP.")
        cta = "binary_yes_no"
    else:
        facts, fact_used = scalar_facts(payload)
        used.extend(fact_used)
        fact_bit = ""
        if facts:
            fact_bit = "On file: " + "; ".join(facts) + "."
        elif offers:
            fact_bit = f"Active offer: {offers[0]}."
            used.append("offers.title")
        elif item and item.get("title"):
            fact_bit = f"{item['title']}."
            used.append("digest.title")
        place = f" for {biz}" if biz else ""
        ask = "Reply YES and I will draft the next step, or STOP." if cta == "binary_yes_no" else "Want me to draft the next step?"
        body = join_parts(f"{name}, update{place}.", fact_bit, ask)

    body = clean_body(body, category, merchant, trigger)
    rationale = "Grounded fallback using " + (", ".join(used) if used else "identity and trigger.kind") + f"; kind={kind}."
    return {"body": body, "cta": cta, "rationale": rationale}


def prompt_bundle(category: dict | None, merchant: dict | None, trigger: dict | None, customer: dict | None) -> dict:
    voice = (category or {}).get("voice") or {}
    safe_trigger = None
    if trigger:
        safe_trigger = {
            "id": trigger.get("id"),
            "kind": trigger.get("kind"),
            "scope": trigger.get("scope"),
            "urgency": trigger.get("urgency"),
            "payload": trigger.get("payload"),
        }
    return {
        "category_slug": (category or {}).get("slug"),
        "voice_tone": voice.get("tone"),
        "vocab_allowed": (voice.get("vocab_allowed") or [])[:12],
        "vocab_taboo": taboo_phrases(category),
        "digest_item": digest_item(category, trigger),
        "peer_stats": (category or {}).get("peer_stats"),
        "merchant_identity": (merchant or {}).get("identity"),
        "subscription": (merchant or {}).get("subscription"),
        "performance": (merchant or {}).get("performance"),
        "active_offers": active_offers(merchant),
        "customer_aggregate": (merchant or {}).get("customer_aggregate"),
        "trigger": safe_trigger,
        "customer": customer,
    }


def cache_material(task: str, ctx: dict, merchant: dict | None, trigger: dict | None, customer: dict | None, message: str | None, history: list | None) -> str:
    slug = (merchant or {}).get("category_slug")
    merchant_id = (merchant or {}).get("merchant_id")
    trigger_lookup = (trigger or {}).get("_lookup_id") or (trigger or {}).get("id")
    customer_id = (customer or {}).get("customer_id") if customer else None
    payload = {
        "task": task,
        "model": MODEL_NAME,
        "temperature": 0,
        "category_version": stored_version(ctx, "category", slug),
        "merchant_version": stored_version(ctx, "merchant", merchant_id),
        "trigger_version": stored_version(ctx, "trigger", trigger_lookup),
        "customer_version": stored_version(ctx, "customer", customer_id),
        "trigger_id": trigger_lookup,
        "customer_id": customer_id,
        "message": message,
        "history": history or [],
    }
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


COMPOSE_RULES = (
    "Write one WhatsApp message. Use ONLY facts in the JSON. "
    "Do not invent numbers, dates, places, phone numbers, slots, or citations. "
    "Zero URLs. Do not use any vocab_taboo phrase. "
    "One ask, and it must be the last sentence. Peer tone, not hype. "
    "Use the owner first name when present. "
    "If the customer or merchant language includes Hindi, a short Hindi-English mix is allowed; otherwise English. "
    "If customer is present, speak as the merchant to that customer. "
    'Return JSON with keys body, cta, rationale. '
    "cta is one of open_ended, binary_yes_no, multi_choice_slot, none. "
    "Use multi_choice_slot only when the payload already lists slots. "
    "Use binary_yes_no for an action ask and open_ended for pure information."
)


def get_genai_client():
    global _genai_client
    key = api_key()
    if not key:
        return None
    with _genai_guard:
        if _genai_client is None:
            from google import genai

            _genai_client = genai.Client(api_key=key)
        return _genai_client


def generate_text(prompt: str, timeout: float) -> str | None:
    if not api_key():
        return None

    def call() -> str:
        from google.genai import types

        client = get_genai_client()
        if client is None:
            return ""
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
                max_output_tokens=600,
            ),
        )
        return getattr(response, "text", None) or ""

    future = EXECUTOR.submit(call)
    try:
        return future.result(timeout=timeout)
    except Exception:
        return None


def parse_llm_json(raw: str | None) -> dict | None:
    if not raw:
        return None
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    body = data.get("body")
    if not isinstance(body, str) or not body.strip():
        return None
    cta = data.get("cta") or "open_ended"
    rationale = data.get("rationale") or "Composed by gemini-2.5-flash from stored context."
    return {"body": body.strip(), "cta": str(cta), "rationale": str(rationale)}


def accept_llm(parsed: dict | None, category: dict | None, merchant: dict | None, trigger: dict | None) -> dict | None:
    if not parsed:
        return None
    raw_body = parsed["body"]
    if has_url(raw_body) or has_taboo(raw_body, category):
        return None
    cleaned = clean_body(raw_body, category, merchant, trigger)
    if not cleaned or has_url(cleaned) or has_taboo(cleaned, category):
        return None
    allowed = {"open_ended", "binary_yes_no", "multi_choice_slot", "binary_confirm_cancel", "none"}
    cta = parsed.get("cta") or ""
    if cta not in allowed:
        cta = default_cta(trigger or {}, is_customer_facing(trigger or {}))
    return {"body": cleaned, "cta": cta, "rationale": parsed.get("rationale") or "Composed by gemini-2.5-flash from stored context."}


def compose_with_model(task: str, ctx: dict, category: dict | None, merchant: dict | None, trigger: dict | None, customer: dict | None, message: str | None, history: list | None, timeout: float) -> dict | None:
    key = cache_material(task, ctx, merchant, trigger, customer, message, history)
    cached = cache_get(key)
    if cached and not has_url(cached.get("body", "")) and not has_taboo(cached.get("body", ""), category):
        return cached
    bundle = prompt_bundle(category, merchant, trigger, customer)
    history_blob = ""
    if history:
        history_blob = "\n\nCONVERSATION:\n" + json.dumps(history, ensure_ascii=False)
    message_blob = f"\n\nLATEST_MESSAGE:\n{message}" if message else ""
    prompt = COMPOSE_RULES + "\n\nCONTEXT:\n" + json.dumps(bundle, ensure_ascii=False, default=str) + history_blob + message_blob
    parsed = accept_llm(parse_llm_json(generate_text(prompt, timeout)), category, merchant, trigger)
    if parsed:
        cache_put(key, parsed)
    return parsed


def template_params(merchant: dict | None, trigger: dict, customer: dict | None, body: str) -> list[str]:
    if is_customer_facing(trigger) and customer:
        name = ((customer.get("identity") or {}).get("name")) or owner_name(merchant)
    else:
        name = owner_name(merchant)
    ask = body
    fact = body
    for marker in (" Reply ", " Want me ", " Want ", " Quick check "):
        index = body.rfind(marker)
        if index > 0:
            fact = body[:index].strip()
            ask = body[index:].strip()
            break
    return [str(name), fact[:300], ask[:200]]


def build_action(trigger: dict, composed: dict, merchant: dict | None, customer: dict | None) -> dict:
    merchant_id = trigger.get("merchant_id")
    customer_facing = is_customer_facing(trigger)
    customer_id = trigger.get("customer_id") if customer_facing else None
    trigger_id = trigger.get("id") or trigger.get("_lookup_id")
    kind = trigger.get("kind") or "generic"
    prefix = "merchant" if customer_facing else "vera"
    return {
        "conversation_id": f"conv_{merchant_id}_{trigger_id}",
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": "merchant_on_behalf" if customer_facing else "vera",
        "trigger_id": trigger_id,
        "template_name": f"{prefix}_{kind}_v1",
        "template_params": template_params(merchant, trigger, customer, composed["body"]),
        "body": composed["body"],
        "cta": composed["cta"],
        "suppression_key": trigger.get("suppression_key") or "",
        "rationale": composed["rationale"],
    }


def load_related(ctx: dict, trigger: dict) -> tuple[dict | None, dict | None, dict | None]:
    merchant = stored_payload(ctx, "merchant", trigger.get("merchant_id"))
    category = stored_payload(ctx, "category", (merchant or {}).get("category_slug"))
    customer = None
    if is_customer_facing(trigger):
        customer = stored_payload(ctx, "customer", trigger.get("customer_id"))
    return category, merchant, customer


def extra_clause(merchant: dict | None, trigger: dict | None, turn_count: int) -> str:
    perf = (merchant or {}).get("performance") or {}
    if perf.get("views") is not None:
        window = perf.get("window_days", 30)
        return f" Views on file: {perf['views']} in {window} days."
    offers = active_offers(merchant)
    if offers:
        return f" Active offer still on file: {offers[0]}."
    if trigger and trigger.get("kind"):
        return f" Open item: {str(trigger['kind']).replace('_', ' ')}."
    return f" Follow-up {turn_count}."


def avoid_repeat(body: str, prior_bodies: list[str], merchant: dict | None, trigger: dict | None, category: dict | None, turn_count: int) -> str:
    if body not in prior_bodies:
        return body
    updated = clean_body(body + extra_clause(merchant, trigger, turn_count), category, merchant, trigger)
    if updated in prior_bodies:
        updated = clean_body(f"{body} Note {turn_count}.", category, merchant, trigger)
    return updated


def remember_actions(actions: list[dict], triggers_by_conv: dict[str, str]) -> list[dict]:
    kept = []
    with LOCK:
        for action in actions:
            suppression = action.get("suppression_key") or ""
            conv_id = action["conversation_id"]
            if suppression and suppression in sent_suppression_keys:
                continue
            existing = conversations.get(conv_id)
            if existing and any(turn.get("role") == "bot" for turn in existing["turns"]):
                continue
            conv = existing or new_conversation(triggers_by_conv.get(conv_id))
            conversations[conv_id] = conv
            conv["trigger_id"] = triggers_by_conv.get(conv_id) or conv.get("trigger_id")
            conv["merchant_id"] = action.get("merchant_id")
            conv["customer_id"] = action.get("customer_id")
            conv["last_bodies"].append(action["body"])
            conv["turns"].append({"role": "bot", "message": action["body"], "action": "send"})
            if suppression:
                sent_suppression_keys.add(suppression)
            kept.append(action)
    return kept


def is_hostile(message: str) -> bool:
    text = norm_text(message)
    return any(pattern in text for pattern in HOSTILE_PATTERNS)


def is_auto(message: str, conv: dict) -> bool:
    text = norm_text(message)
    if any(pattern in text for pattern in AUTO_PATTERNS):
        return True
    inbounds = [turn["message"] for turn in conv["turns"] if turn.get("role") != "bot"]
    prior = [norm_text(item).strip() for item in inbounds[:-1]]
    return text.strip() in prior and text.strip() != ""


def is_commitment(message: str) -> bool:
    text = norm_text(message)
    phrases = ("let's do it", "lets do it", "let us do it", "go ahead", "what's next", "whats next", "kar do")
    if any(phrase in text for phrase in phrases):
        return True
    return bool(re.search(r"\bconfirm\b", text))


def is_offtopic(message: str) -> bool:
    text = norm_text(message)
    return any(pattern in text for pattern in OFFTOPIC_PATTERNS)


def bot_has_sent(conv: dict) -> bool:
    return any(turn.get("role") == "bot" for turn in conv["turns"]) or bool(conv.get("last_bodies"))


def commitment_body(merchant: dict | None, trigger: dict | None, category: dict | None) -> str:
    name = owner_name(merchant) if merchant else "there"
    fact = ""
    if trigger:
        payload = trigger.get("payload") or {}
        if isinstance(payload, dict) and payload.get("intent_topic"):
            fact = " Topic on file: " + str(payload["intent_topic"]).replace("_", " ") + "."
        elif merchant and active_offers(merchant):
            fact = " Active offer on file: " + active_offers(merchant)[0] + "."
        elif isinstance(payload, dict) and payload.get("metric") and payload.get("delta_pct") is not None:
            delta = format_delta(payload.get("delta_pct"))
            if delta:
                amount, direction = delta
                fact = f" {payload['metric']} is {direction} {amount}."
    body = f"{name}, drafting the next step now.{fact} Reply CONFIRM to proceed. Sending is next."
    cleaned = clean_body(body, category, merchant, trigger)
    lowered = cleaned.lower()
    if any(pattern in lowered for pattern in QUALIFYING_PATTERNS):
        cleaned = clean_body(f"{name}, drafting the next step now. Reply CONFIRM to proceed. Sending is next.", category, merchant, trigger)
    return cleaned


def offtopic_body(merchant: dict | None, trigger: dict | None, category: dict | None) -> str:
    name = owner_name(merchant) if merchant else "there"
    kind = str((trigger or {}).get("kind") or "open item").replace("_", " ")
    body = (
        f"{name}, I will leave GST, tax filing, and loans to your CA. "
        f"Coming back to {kind}: I will draft the next step. Reply YES to proceed."
    )
    return clean_body(body, category, merchant, trigger)


def auto_nudge(merchant: dict | None, category: dict | None, trigger: dict | None) -> str:
    name = owner_name(merchant) if merchant else "there"
    body = f"{name}, this looks like an auto-reply. Reply YES when the owner is free, or STOP."
    return clean_body(body, category, merchant, trigger)


def followup_fallback(merchant: dict | None, trigger: dict | None, customer: dict | None, category: dict | None, message: str) -> dict:
    snippet = squash(strip_urls(message))[:80]
    if trigger and merchant:
        base = grounded_fallback(category, merchant, trigger, customer)
        body = clean_body(f"Noted: {snippet}. {base['body']}", category, merchant, trigger)
        rationale = "Follow-up fallback continuing the stored trigger. " + base["rationale"]
        return {"body": body, "cta": base["cta"], "rationale": rationale}
    body = clean_body(
        f"Noted: {snippet}. I will draft the next step from the context already on file. Reply YES to proceed.",
        category,
        merchant,
        trigger,
    )
    return {"body": body, "cta": "open_ended", "rationale": "Follow-up fallback with no stored trigger; acknowledgement only."}


def route_reply(conv: dict, message: str, merchant: dict | None, trigger: dict | None, customer: dict | None, category: dict | None, auto_reply_count: int | None = None) -> dict:
    if conv.get("mode") == "ended":
        return {"action": "end", "rationale": "Conversation already closed.", "mode": "ended"}
    if is_hostile(message):
        return {
            "action": "end",
            "rationale": "Merchant opted out or was hostile. Closing and suppressing further ticks for this merchant.",
            "mode": "ended",
            "opt_out": True,
        }
    if is_auto(message, conv):
        prior_count = auto_reply_count if auto_reply_count is not None else int(conv.get("auto_reply_count") or 0)
        count = prior_count + 1
        base = {"auto_reply_count": count}
        if count >= 3:
            return {**base, "action": "end", "mode": "ended", "rationale": "Auto-reply repeated with no real reply. Closing the conversation."}
        if count == 2:
            return {**base, "action": "wait", "wait_seconds": 86400, "rationale": "Same auto-reply again. Waiting 24h for the owner."}
        if bot_has_sent(conv):
            body = auto_nudge(merchant, category, trigger)
            return {**base, "action": "send", "body": body, "cta": "binary_yes_no", "rationale": "First auto-reply after an outbound. One nudge for the owner, then back off."}
        return {**base, "action": "wait", "wait_seconds": 14400, "rationale": "Canned auto-reply and no outbound yet. Backing off 4 hours."}
    if is_commitment(message):
        body = commitment_body(merchant, trigger, category)
        return {
            "action": "send",
            "body": body,
            "cta": "binary_confirm_cancel",
            "rationale": "Explicit commitment. Switching from pitch to action and stating the next step.",
            "mode": "action",
        }
    if is_offtopic(message):
        body = offtopic_body(merchant, trigger, category)
        return {
            "action": "send",
            "body": body,
            "cta": "open_ended",
            "rationale": "Off-topic ask declined. Redirecting to the open trigger without ending.",
        }
    return {"needs_llm": True}


def public_reply(decision: dict) -> dict:
    action = decision["action"]
    if action == "wait":
        return {"action": "wait", "wait_seconds": decision["wait_seconds"], "rationale": decision["rationale"]}
    if action == "end":
        return {"action": "end", "rationale": decision["rationale"]}
    return {"action": "send", "body": decision["body"], "cta": decision.get("cta") or "open_ended", "rationale": decision["rationale"]}


def apply_reply_side_effects(conversation_id: str, decision: dict, merchant_id: str | None) -> None:
    with LOCK:
        conv = conversations.get(conversation_id)
        if conv is None:
            return
        if "auto_reply_count" in decision:
            conv["auto_reply_count"] = decision["auto_reply_count"]
        if decision.get("mode"):
            conv["mode"] = decision["mode"]
        if decision.get("opt_out") and merchant_id:
            opted_out_merchants.add(merchant_id)
        if decision.get("action") == "send" and decision.get("body"):
            conv["last_bodies"].append(decision["body"])
            conv["turns"].append({"role": "bot", "message": decision["body"], "action": "send"})


class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


@app.exception_handler(RequestValidationError)
async def malformed(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"accepted": False, "reason": "malformed", "details": str(exc.errors())})


@app.get("/v1/healthz")
def healthz():
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": context_counts()}


@app.get("/v1/metadata")
def metadata():
    return {
        "team_name": TEAM_NAME,
        "team_members": TEAM_MEMBERS,
        "model": MODEL_NAME,
        "approach": "Grounded fallback with gemini-2.5-flash at temperature 0 and an in-memory cache",
        "contact_email": CONTACT_EMAIL,
        "version": BOT_VERSION,
        "submitted_at": SUBMITTED_AT,
    }


@app.post("/v1/context")
def push_context(body: CtxBody):
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": "scope must be category, merchant, customer, or trigger"},
        )
    key = (body.scope, body.context_id)
    with LOCK:
        current = contexts.get(key)
        if current and current["version"] >= body.version:
            return JSONResponse(
                status_code=409,
                content={"accepted": False, "reason": "stale_version", "current_version": current["version"]},
            )
        contexts[key] = {"version": body.version, "payload": body.payload, "stored_at": utc_now_iso()}
        stored_at = contexts[key]["stored_at"]
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": stored_at}


@app.post("/v1/teardown")
def teardown():
    with LOCK:
        contexts.clear()
        conversations.clear()
        merchant_auto_reply_counts.clear()
        sent_suppression_keys.clear()
        opted_out_merchants.clear()
        compose_cache.clear()
    return {"cleared": True}


@app.post("/v1/tick")
def tick(body: TickBody):
    now = parse_dt(body.now)
    ctx, sent, opted_out, open_convs = snapshot_state()
    winners = select_triggers(now, body.available_triggers, ctx, sent, opted_out, open_convs)
    prepared = []
    for trigger in winners:
        category, merchant, customer = load_related(ctx, trigger)
        composed = grounded_fallback(category, merchant, trigger, customer)
        prepared.append((trigger, category, merchant, customer, composed))

    started = time.time()
    final = []
    for trigger, category, merchant, customer, composed in prepared:
        chosen = composed
        if api_key() and time.time() - started < TICK_LLM_BUDGET_S:
            model_out = compose_with_model("tick", ctx, category, merchant, trigger, customer, None, None, TICK_LLM_TIMEOUT_S)
            if model_out:
                chosen = model_out
        chosen = {
            "body": clean_body(chosen["body"], category, merchant, trigger),
            "cta": chosen["cta"],
            "rationale": chosen["rationale"],
        }
        final.append((trigger, merchant, customer, chosen))

    actions = []
    lookup_ids = {}
    for trigger, merchant, customer, composed in final:
        action = build_action(trigger, composed, merchant, customer)
        actions.append(action)
        lookup_ids[action["conversation_id"]] = trigger.get("_lookup_id") or trigger.get("id")
    return {"actions": remember_actions(actions, lookup_ids)}


@app.post("/v1/reply")
def reply(body: ReplyBody):
    with LOCK:
        conv = conversations.get(body.conversation_id)
        if conv is None:
            conv = new_conversation()
            conversations[body.conversation_id] = conv
        if body.merchant_id:
            conv["merchant_id"] = body.merchant_id
        if body.customer_id:
            conv["customer_id"] = body.customer_id
        conv["turns"].append({"role": body.from_role, "message": body.message, "turn": body.turn_number})
        conv_snap = copy.deepcopy(conv)
        merchant_id = conv.get("merchant_id")
        customer_id = conv.get("customer_id")
        trigger_id = conv.get("trigger_id")
        ctx = {key: {"version": rec["version"], "payload": rec["payload"]} for key, rec in contexts.items()}

    merchant = stored_payload(ctx, "merchant", merchant_id)
    customer = stored_payload(ctx, "customer", customer_id)
    trigger = stored_payload(ctx, "trigger", trigger_id)
    if trigger and trigger_id:
        trigger = copy.deepcopy(trigger)
        trigger["_lookup_id"] = trigger_id
    category = stored_payload(ctx, "category", (merchant or {}).get("category_slug"))

    with LOCK:
        auto_reply_count = None
        if merchant_id:
            auto_reply_count = max(
                merchant_auto_reply_counts.get(merchant_id, 0),
                int(conv_snap.get("auto_reply_count") or 0),
            )
        decision = route_reply(
            conv_snap,
            body.message,
            merchant,
            trigger,
            customer,
            category,
            auto_reply_count=auto_reply_count,
        )
        if merchant_id and "auto_reply_count" in decision:
            merchant_auto_reply_counts[merchant_id] = decision["auto_reply_count"]
    if decision.get("needs_llm"):
        history = [{"role": turn.get("role"), "message": turn.get("message")} for turn in conv_snap["turns"]]
        model_out = compose_with_model("reply", ctx, category, merchant, trigger, customer, body.message, history, REPLY_LLM_TIMEOUT_S)
        composed = model_out or followup_fallback(merchant, trigger, customer, category, body.message)
        body_text = avoid_repeat(composed["body"], list(conv_snap.get("last_bodies") or []), merchant, trigger, category, len(conv_snap["turns"]))
        decision = {
            "action": "send",
            "body": body_text,
            "cta": composed.get("cta") or "open_ended",
            "rationale": composed.get("rationale") or "Continuing the stored conversation.",
        }
    elif decision.get("action") == "send":
        decision["body"] = avoid_repeat(
            decision["body"],
            list(conv_snap.get("last_bodies") or []),
            merchant,
            trigger,
            category,
            len(conv_snap["turns"]),
        )

    apply_reply_side_effects(body.conversation_id, decision, merchant_id)
    return public_reply(decision)
