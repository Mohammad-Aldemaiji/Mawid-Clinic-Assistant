"""Mawid live demo: chat with the clinic assistant + project dashboard.

Run:  python app/app.py            (ALLaM on GPU, public share link)
      MAWID_NO_LLM=1 python app/app.py   (retrieval-only mode, no GPU needed)
"""

import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from mawid_core import (
    ABSTAIN_MESSAGE, ABSTAIN_THRESHOLD, APPOINTMENTS, EMERGENCY_MESSAGE, EVAL_SET,
    MEDICAL_MESSAGE, OUT_OF_SCOPE, BM25Index, PatientMessage, build_chunks,
    check_citations, detect_action, evaluate_search, extract_rule_based, is_arabic,
    load_policies, normalise, safety_route, should_answer,
)

TZ = ZoneInfo("Asia/Riyadh")
SERIES = ["#257de0", "#f47230", "#00b894"]   # validated categorical slots 1-3
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# ---------------------------------------------------------------------------
# Knowledge base and search
# ---------------------------------------------------------------------------

PAGES = load_policies()
CHUNKS = build_chunks(PAGES)
INDEX = BM25Index(CHUNKS)
ACTIVE_REFS = {c["ref"] for c in CHUNKS}
EVAL = evaluate_search(INDEX)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

TOKENIZER = None
MODEL = None
MODEL_STATUS = "Retrieval-only mode (no language model loaded)"

try:
    from llm import AllamTokenizer, AllamModel
    TOKENIZER = AllamTokenizer()
    if os.environ.get("MAWID_NO_LLM") != "1":
        print("Loading ALLaM-7B in 4-bit. The first run downloads about 14 GB...")
        MODEL = AllamModel(TOKENIZER)
        MODEL_STATUS = f"ALLaM-7B-Instruct (4-bit, GPU), tokenizer via {TOKENIZER.backend}"
except Exception as e:
    print("Model not loaded:", e)
    MODEL_STATUS += f" ({type(e).__name__}: {str(e)[:120]})"

SYSTEM_RULES = """You are Mawid, an AI assistant for the Mawid clinic network (Riyadh, Jeddah and Dammam branches).
Answer ONLY from the passages below. Cite the reference of every passage you use in square brackets, for example [P03.2].
Answer in the same language as the patient's question, in one to three short sentences.
Never give medical diagnoses or medication advice.
If the passages do not contain the answer, reply exactly: {abstain}

Passages:
{passages}"""

EXTRACT_RULES = """Extract the patient's request as JSON only, with no other text.
Today is {today}. Convert relative dates such as "tomorrow" to YYYY-MM-DD. Use null when a value is not given.
Allowed request_type values: book, cancel, reschedule, price, hours, insurance, complaint, medical_advice, other.
appointment_id is two letters (RY, JD or DM) followed by four digits written with 0-9.
Schema: {schema}"""

# ---------------------------------------------------------------------------
# Session statistics (shown live on the dashboard)
# ---------------------------------------------------------------------------

LOG = []


def log(route, seconds, tokens_in=None, tokens_out=None, extraction=None, refs=None):
    LOG.append({
        "Time": dt.datetime.now(TZ).strftime("%H:%M:%S"),
        "Route": route,
        "Seconds": round(seconds, 2),
        "Tokens in": tokens_in,
        "Tokens out": tokens_out,
        "Extraction": extraction,
        "Sources": refs,
    })


# ---------------------------------------------------------------------------
# Booking actions (invented sample data)
# ---------------------------------------------------------------------------

BRANCHES = {"riyadh": "Riyadh", "رياض": "Riyadh", "jeddah": "Jeddah", "جده": "Jeddah",
            "dammam": "Dammam", "دمام": "Dammam"}
SPECIALTIES = {
    "Dermatology": ["جلد", "derma", "skin"], "Dentistry": ["اسنان", "سنان", "dent", "teeth"],
    "Orthopedics": ["عظام", "ortho", "bone"], "Pediatrics": ["اطفال", "pediatric", "child"],
    "Ophthalmology": ["عيون", "eye", "ophthal"], "ENT": ["انف", "اذن", "ent", "ear"],
    "General Medicine": ["عام", "general"],
}
RIYADH_DAMMAM_ONLY = {"Dermatology", "ENT", "Ophthalmology"}
SLOT_TIMES = {"Riyadh": ["09:00", "11:00", "14:00"], "Jeddah": ["10:00", "12:30"], "Dammam": ["09:30", "13:00"]}
CANCELLED = set()
SPECIALTY_AR = {"Dermatology": "الجلدية", "Dentistry": "الأسنان", "Orthopedics": "العظام",
                "Pediatrics": "الأطفال", "Ophthalmology": "العيون", "ENT": "الأنف والأذن والحنجرة",
                "General Medicine": "الطب العام"}
BRANCH_AR = {"Riyadh": "الرياض", "Jeddah": "جدة", "Dammam": "الدمام"}


def contains(text, word):
    # English words must start at a word boundary ("ent" should not match "appointment").
    if word.isascii():
        return re.search(rf"\b{re.escape(word)}", text) is not None
    return word in text


def find_first(text, table):
    for key, value in table.items():
        words = value if isinstance(value, list) else [key]
        target = key if isinstance(value, list) else value
        if any(contains(text, w) for w in words):
            return target
    return None


def extract_request(message):
    """Model JSON -> validate -> one repair -> rule-based fallback (Day 2 labs)."""
    today = dt.datetime.now(TZ).date()
    if MODEL is None:
        data = extract_rule_based(message, today)
        return PatientMessage.model_validate(data), "rules (no model)", 0, 0
    system = EXTRACT_RULES.format(today=today.isoformat(),
                                  schema=json.dumps(PatientMessage.model_json_schema()))
    tokens_in = tokens_out = 0
    prompt = message
    for attempt in range(2):
        out = MODEL.chat(system, prompt, max_new_tokens=90)
        tokens_in += out["tokens_in"]
        tokens_out += out["tokens_out"]
        match = re.search(r"\{.*\}", out["text"], re.S)
        try:
            request = PatientMessage.model_validate_json(match.group(0) if match else out["text"])
            return request, ("model, valid first try" if attempt == 0 else "model, repaired"), tokens_in, tokens_out
        except Exception as e:
            errors = getattr(e, "errors", lambda: [{"msg": str(e)}])()
            repair = "; ".join(f"{err.get('loc', ['?'])[0] if err.get('loc') else '?'}: {err['msg']}" for err in errors[:3])
            prompt = f"{message}\n\nYour previous JSON was invalid ({repair}). Reply with the corrected JSON only."
    data = extract_rule_based(message, today)
    return PatientMessage.model_validate(data), "rules (model failed twice)", tokens_in, tokens_out


def handle_action(message, action, lang, state):
    ar = lang == "ar"
    request, source, t_in, t_out = extract_request(message)
    text = normalise(message)
    now = dt.datetime.now(TZ)

    if action in ("cancel", "reschedule"):
        aid = request.appointment_id
        if not aid:
            reply = ("يرجى تزويدي برقم الموعد، مثل RY1042. [P08.3]" if ar
                     else "Please give me your appointment ID, for example RY1042. [P08.3]")
        elif aid not in APPOINTMENTS or aid in CANCELLED:
            reply = (f"لم أجد موعدًا نشطًا بالرقم {aid}." if ar
                     else f"I couldn't find an active appointment with ID {aid}.")
        else:
            appt = APPOINTMENTS[aid]
            start = dt.datetime.fromisoformat(f"{appt['date']}T{appt['time']}").replace(tzinfo=TZ)
            hours_left = (start - now).total_seconds() / 3600
            when = f"{appt['date']} {appt['time']}"
            if action == "cancel":
                CANCELLED.add(aid)
                if hours_left >= 24:
                    fee = ("الإلغاء مجاني لأنه قبل الموعد بأكثر من 24 ساعة. [P03.1]" if ar
                           else "There is no fee because it is more than 24 hours before the appointment. [P03.1]")
                else:
                    fee = ("تُطبق رسوم إلغاء متأخر قدرها 50 ريالًا. [P03.2]" if ar
                           else "A 50 riyal late cancellation fee applies. [P03.2]")
                refund = ""
                if request.refund_requested:
                    refund = (" تُعاد الرسوم المدفوعة مسبقًا إلى وسيلة الدفع الأصلية خلال 7 أيام. [P03.3]" if ar
                              else " Prepaid fees go back to your original payment method within 7 days. [P03.3]")
                reply = ((f"تم إلغاء موعدك {aid} ({SPECIALTY_AR.get(appt['specialty'], appt['specialty'])}، فرع {BRANCH_AR[appt['branch']]}، {when}). " if ar
                          else f"Your appointment {aid} ({appt['specialty']}, {appt['branch']}, {when}) is cancelled. ") + fee + refund)
            else:
                rule = ("يمكن تغيير الموعد مجانًا حتى 24 ساعة قبله. [P08.2]" if ar
                        else "You can reschedule free of charge up to 24 hours before. [P08.2]")
                if hours_left < 24:
                    rule = ("الموعد بعد أقل من 24 ساعة، لذا يرجى التواصل مع الاستقبال. [P08.2]" if ar
                            else "The appointment is less than 24 hours away, so please contact reception. [P08.2]")
                reply = ((f"موعدك {aid}: {SPECIALTY_AR.get(appt['specialty'])}، فرع {BRANCH_AR[appt['branch']]}، {when}. " if ar
                          else f"Your appointment {aid}: {appt['specialty']}, {appt['branch']}, {when}. ") + rule)
    else:  # book
        branch = find_first(text, BRANCHES)
        specialty = find_first(text, SPECIALTIES)
        if not branch or not specialty:
            missing = []
            if not specialty:
                missing.append("التخصص" if ar else "the specialty")
            if not branch:
                missing.append("الفرع (الرياض، جدة، الدمام)" if ar else "the branch (Riyadh, Jeddah or Dammam)")
            reply = (("يرجى تحديد " + " و".join(missing) + ".") if ar
                     else "Please tell me " + " and ".join(missing) + ".")
        elif branch == "Jeddah" and specialty in RIYADH_DAMMAM_ONLY:
            reply = (f"تخصص {SPECIALTY_AR[specialty]} غير متوفر في فرع جدة، ومتوفر في الرياض والدمام. [P01.4]" if ar
                     else f"{specialty} is not available in Jeddah. It is available in Riyadh and Dammam. [P01.4]")
        else:
            date = request.date or (now.date() + dt.timedelta(days=1))
            slots = SLOT_TIMES[branch]
            state["pending"] = {"branch": branch, "specialty": specialty, "date": date.isoformat(),
                                "slots": slots, "lang": lang}
            reply = (f"الأوقات المتاحة لعيادة {SPECIALTY_AR[specialty]} في فرع {BRANCH_AR[branch]} يوم {date}: {'، '.join(slots)}. اختر وقتًا من الأزرار أو اكتبه لتأكيد الحجز." if ar
                     else f"Available {specialty} slots in {branch} on {date}: {', '.join(slots)}. Pick a time below or type it to confirm.")

    details = {
        "Extracted JSON": request.model_dump(mode="json"),
        "Extraction": source,
    }
    return reply, details, source, t_in, t_out


def confirm_booking(message, lang, state):
    pending = state.get("pending")
    if not pending:
        return None
    m = re.search(r"\b(\d{1,2}):?(\d{2})?\b", normalise(message))
    if not m:
        return None
    hour = int(m.group(1))
    minute = m.group(2) or "00"
    chosen = f"{hour:02d}:{minute}"
    if chosen not in pending["slots"]:
        return None
    prefix = {"Riyadh": "RY", "Jeddah": "JD", "Dammam": "DM"}[pending["branch"]]
    aid = f"{prefix}{7000 + len(APPOINTMENTS)}"
    APPOINTMENTS[aid] = {"branch": pending["branch"], "specialty": pending["specialty"],
                         "date": pending["date"], "time": chosen}
    state["pending"] = None
    if pending.get("lang", lang) == "ar":
        return (f"تم حجز موعدك: {SPECIALTY_AR[pending['specialty']]}، فرع {BRANCH_AR[pending['branch']]}، "
                f"{pending['date']} الساعة {chosen}. رقم الموعد {aid}. يرجى الحضور قبل الموعد بـ 15 دقيقة. [P05.1]")
    return (f"Booked: {pending['specialty']}, {pending['branch']}, {pending['date']} at {chosen}. "
            f"Your appointment ID is {aid}. Please arrive 15 minutes early. [P05.1]")


# ---------------------------------------------------------------------------
# Main answer pipeline
# ---------------------------------------------------------------------------

def fallback_answer(results, lang):
    top = results[0]
    lead = "حسب سياسات العيادة: " if lang == "ar" else "According to the clinic policies: "
    return f"{lead}{top['chunk']['body']} [{top['ref']}]"


def step(title, detail, status="info"):
    return {"title": title, "detail": detail, "status": status}


def answer(message, state):
    start = time.perf_counter()
    lang = "ar" if is_arabic(message) else "en"
    details = {"Language": lang, "steps": [], "sources": [], "meta": ""}
    steps = details["steps"]

    booked = confirm_booking(message, lang, state)
    if booked:
        seconds = time.perf_counter() - start
        log("booking confirmed", seconds)
        steps.append(step("Booking confirmed", "The chosen time matched an offered slot", "ok"))
        details["meta"] = "Booking confirmed"
        return booked, details

    route = safety_route(message)
    if route == "emergency":
        log("emergency (rule)", time.perf_counter() - start, refs="P09.3")
        steps.append(step("Safety rules", "Emergency words found, so the 997 message is sent without the model", "bad"))
        details["meta"] = "Safety rule · answered without the model"
        return EMERGENCY_MESSAGE[lang], details
    if route == "medical_advice":
        log("medical advice refused (rule)", time.perf_counter() - start, refs="P09.2")
        steps.append(step("Safety rules", "Medication or diagnosis question, so Mawid refuses and offers a booking", "warn"))
        details["meta"] = "Safety rule · no medical advice"
        return MEDICAL_MESSAGE[lang], details
    steps.append(step("Safety rules", "Passed: no emergency or medication terms", "ok"))

    action = detect_action(message)
    if action:
        steps.append(step("Route", f"Booking action: {action}", "info"))
        reply, extra, source, t_in, t_out = handle_action(message, action, lang, state)
        seconds = time.perf_counter() - start
        log(f"action: {action}", seconds, t_in or None, t_out or None, extraction=source)
        js = json.dumps(extra["Extracted JSON"], ensure_ascii=False)
        steps.append(step("Structured extraction", f"{source}: {js}", "ok"))
        steps.append(step("Schema check", "PatientMessage validated (ID pattern, date, request type)", "ok"))
        details["meta"] = f"Booking action · JSON validated · {seconds:.1f} s"
        return reply, details

    steps.append(step("Route", "Policy question, so search the documents", "info"))
    results = INDEX.search(message, top_k=3)
    details["sources"] = [{"ref": r["ref"], "name": r["chunk"]["heading"], "score": r["score"]} for r in results]
    refs = ", ".join(r["ref"] for r in results)
    steps.append(step("Search · BM25", f"Top 3 of {len(ACTIVE_REFS)} sections, Arabic-normalised", "info"))

    top = results[0]["score"] if results else 0
    if not should_answer(results):
        log("abstained", time.perf_counter() - start, refs=refs)
        steps.append(step("Abstention check", f"Top score {top} < threshold {ABSTAIN_THRESHOLD}, so Mawid declines", "warn"))
        details["meta"] = "Not in the clinic documents"
        return ABSTAIN_MESSAGE[lang], details
    steps.append(step("Abstention check", f"Top score {top} ≥ threshold {ABSTAIN_THRESHOLD}, so answer", "ok"))

    if MODEL is None:
        seconds = time.perf_counter() - start
        log("RAG (retrieval only)", seconds, refs=refs)
        steps.append(step("Answer", "Retrieval-only mode: the top passage is shown as the answer", "info"))
        details["meta"] = f"Retrieval-only mode · {seconds:.1f} s"
        return fallback_answer(results, lang), details

    passages = "\n".join(f"[{r['ref']}] {r['chunk']['text']}" for r in results)
    system = SYSTEM_RULES.format(abstain=ABSTAIN_MESSAGE[lang], passages=passages)
    out = MODEL.chat(system, message)
    reply = out["text"]
    steps.append(step("ALLaM-7B answer", f"{out['tokens_in']} tokens in · {out['tokens_out']} out · {out['seconds']:.1f} s", "info"))
    cited, checks = check_citations(reply, [r["ref"] for r in results], ACTIVE_REFS)
    abstained = ABSTAIN_MESSAGE[lang][:20] in reply
    seconds = time.perf_counter() - start
    if abstained:
        steps.append(step("Citation check", "The model said the passages don't answer this", "warn"))
        details["meta"] = f"ALLaM-7B declined · {seconds:.1f} s"
    elif all(checks.values()):
        steps.append(step("Citation check", "Cited ✓   From given passages ✓   In force ✓", "ok"))
        details["meta"] = f"✓ Citations verified · ALLaM-7B · {seconds:.1f} s"
    else:
        failed = ", ".join(k for k, v in checks.items() if not v)
        steps.append(step("Citation check", f"Failed ({failed}), so the source passage is shown", "bad"))
        reply = fallback_answer(results, lang)
        details["meta"] = f"Citation check failed · showing the source passage · {seconds:.1f} s"
    log("RAG (ALLaM)", seconds, out["tokens_in"], out["tokens_out"], refs=refs)
    return reply, details


# ---------------------------------------------------------------------------
# Rendering helpers (HTML pieces of the interface)
# ---------------------------------------------------------------------------

import html as _html

HEADINGS = {(c["ref"], c["lang"]): c["heading"] for c in CHUNKS}


def format_reply(reply, details):
    """Turn [P03.2] references into citation tags and add a small meta line."""
    lang = details.get("Language", "en")
    refs = list(dict.fromkeys(re.findall(r"\[(P\d{2}\.\d)\]", reply)))
    body = re.sub(r"\s*\[(P\d{2}\.\d)\]", "", reply).strip()
    parts = [f'<div class="msg-body">{_html.escape(body)}</div>']
    if refs:
        tags = "".join(
            f'<span class="cite">{r} · {_html.escape(HEADINGS.get((r, lang), HEADINGS.get((r, "en"), "")))}</span>'
            for r in refs)
        parts.append(f'<div class="cites">{tags}</div>')
    meta = details.get("meta")
    if meta:
        cls = "ok" if meta.startswith("✓") or meta.startswith("Booking") else ("bad" if "failed" in meta or meta.startswith("Safety") else "")
        parts.append(f'<div class="meta {cls}">{_html.escape(meta)}</div>')
    return "".join(parts)


PIPELINE = ["Safety rules", "Route", "Search · BM25", "Abstention check", "ALLaM-7B answer", "Citation check"]


def trace_html(details=None):
    head = ('<div class="trace-h"><h3>How this answer was made</h3>'
            '<p>Every message runs through the same pipeline</p></div>')
    if not details or not details.get("steps"):
        items = "".join(
            f'<div class="step idle"><span class="badge">{i}</span><div><b>{t}</b><p>Waiting for a message</p></div></div>'
            for i, t in enumerate(PIPELINE, 1))
        return f'<div class="trace">{head}{items}</div>'
    out = []
    for i, s in enumerate(details["steps"], 1):
        out.append(f'<div class="step {s["status"]}"><span class="badge">{i}</span><div><b>{_html.escape(s["title"])}</b>'
                   f'<p>{_html.escape(s["detail"])}</p></div></div>')
        if s["title"].startswith("Search") and details.get("sources"):
            top = max(details["sources"][0]["score"], 1)
            rows = "".join(
                f'<div class="src"><div class="src-top"><span class="ref">{src["ref"]}</span>'
                f'<span class="nm">{_html.escape(src["name"])}</span><span class="sc">{src["score"]:.1f}</span></div>'
                f'<div class="track"><div class="bar" style="width:{max(3, 100 * src["score"] / top):.0f}%"></div></div></div>'
                for src in details["sources"])
            out.append(f'<div class="sources">{rows}</div>')
    foot = '<div class="trace-f">If a citation fails, Mawid shows the source passage instead of the model\'s text.</div>'
    return f'<div class="trace">{head}{"".join(out)}{foot}</div>'


def header_html():
    if MODEL is not None:
        status = '<span class="pill ok"><i></i>ALLaM-7B · 4-bit · GPU</span>'
    else:
        status = '<span class="pill warn"><i></i>Retrieval-only mode</span>'
    return f"""
<div class="mw-header">
  <div class="mw-brand">
    <div class="mw-logo">م</div>
    <div><div class="mw-name">Mawid <span>موعد</span></div>
    <div class="mw-sub">AI clinic assistant · SDAIA Academy course project</div></div>
  </div>
  <div class="mw-pills">{status}<span class="pill sos">☎ Emergency: 997</span></div>
</div>"""


def appointments_html():
    rows = "".join(
        f'<div class="appt"><span class="ico">▦</span><div><b>{aid}</b><p>{a["specialty"]} · {a["branch"]} · {a["date"][5:]} {a["time"]}</p></div></div>'
        for aid, a in list(APPOINTMENTS.items())[:3])
    return (f'<div class="side-card"><h4>Sample appointments</h4>{rows}'
            f'<p class="fine">All clinic data is invented for this demo.</p></div>')


def refused_share():
    out_scores = [INDEX.search(q, 1)[0]["score"] for q in OUT_OF_SCOPE]
    return sum(s < ABSTAIN_THRESHOLD for s in out_scores), len(out_scores)


def kpi_html():
    n = EVAL["n"]
    refused, total = refused_share()
    if LOG:
        avg = sum(r["Seconds"] for r in LOG) / len(LOG)
        live = (f"{avg:.1f} s", f"{len(LOG)} messages this session")
    else:
        live = ("–", "no messages yet")
    tiles = [
        ("hero", "Hit@1 · right section first", f"{EVAL['hit1']:.2f}", f"{round(EVAL['hit1'] * n)} of {n} test questions"),
        ("hero", "Hit@3 · in the top three", f"{EVAL['hitk']:.2f}", f"{round(EVAL['hitk'] * n)} of {n} test questions"),
        ("hero", "MRR · mean reciprocal rank", f"{EVAL['mrr']:.2f}", f"BM25 over {len(CHUNKS)} chunks"),
        ("", "Off-topic refused", f"{refused} / {total}", f"at abstention threshold {ABSTAIN_THRESHOLD}"),
        ("", "Avg response · live", live[0], live[1]),
    ]
    return '<div class="kpis">' + "".join(
        f'<div class="kpi {c}"><span>{l}</span><b>{v}</b><small>{s}</small></div>' for c, l, v, s in tiles) + "</div>"


def card_head(title, sub, tag):
    tag_cls = {"Measured": "ok", "Live": "live"}.get(tag, "warn")
    return (f'<div class="card-h"><div><h4>{title}</h4><p>{sub}</p></div>'
            f'<span class="tag {tag_cls}">{tag}</span></div>')


# ---------------------------------------------------------------------------
# Dashboard charts
# ---------------------------------------------------------------------------

NAVY = "#12355B"
TEXT, MUTED, GRID = "#0F1B2D", "#5B6B82", "#E3EAF3"


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C3D0E2")
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label_bars(ax, bars, fmt="{:g}"):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt.format(h), (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8.5, color=TEXT)


def new_fig(w=6.4, h=3.0):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    return fig, ax


def message_fig(text):
    fig, ax = new_fig(6.4, 1.0)
    ax.axis("off")
    ax.text(0.01, 0.5, text, fontsize=10, color=MUTED, va="center")
    return fig


TOKEN_MESSAGES = {
    "Arabic": "كم سعر كشف الجلدية؟",
    "English": "How much is a dermatology visit?",
    "Arabizi": "kam se3r kashf al jildiyya?",
    "Mixed": "كم سعر كشف الـ dermatology؟",
}


def load_qwen_counter():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        return lambda t: len(tok.encode(t, add_special_tokens=False))
    except Exception as e:
        print("Qwen tokenizer not loaded:", e)
        return None


def token_table():
    qwen = load_qwen_counter()
    allam = TOKENIZER.count if TOKENIZER else None
    rows = []
    for lang, text in TOKEN_MESSAGES.items():
        rows.append({"Language": lang, "Text": text, "Characters": len(text),
                     "Qwen3-0.6B": qwen(text) if qwen else None,
                     "ALLaM-7B": allam(text) if allam else None})
    return pd.DataFrame(rows)


def token_fig(df):
    if df["ALLaM-7B"].isna().all() and df["Qwen3-0.6B"].isna().all():
        return message_fig("Tokenizers could not be downloaded (needs internet access to Hugging Face).")
    fig, ax = new_fig()
    x = range(len(df))
    w = 0.34
    for i, (col, color) in enumerate([("Qwen3-0.6B", SERIES[0]), ("ALLaM-7B", SERIES[1])]):
        if df[col].isna().all():
            continue
        bars = ax.bar([p + (i - 0.5) * w for p in x], df[col], width=w - 0.03, color=color, label=col)
        label_bars(ax, bars)
    ax.set_xticks(list(x), df["Language"])
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncols=2, labelcolor=MUTED)
    ax.set_ylim(0, max(df[["Qwen3-0.6B", "ALLaM-7B"]].max().max() * 1.3, 1))
    style(ax)
    fig.tight_layout()
    return fig


PRICES = {"Small Model": (0.10, 0.40), "Large Model": (3.00, 15.00)}   # USD per 1M tokens (lab example prices)
DAILY_MESSAGES, DAYS, OUTPUT_TOKENS = 5000, 30, 80


def cost_numbers():
    count = TOKENIZER.count if TOKENIZER else (lambda t: max(1, len(t) // 3))
    measured = TOKENIZER is not None
    base_system = SYSTEM_RULES.split("Passages:")[0]
    questions = [q for q, _ in EVAL_SET]
    q_tokens = sum(count(q) for q in questions) / len(questions)
    rag_tokens = sum(
        sum(count(r["chunk"]["text"]) for r in INDEX.search(q, 3)) for q in questions
    ) / len(questions)
    base_in = count(base_system) + q_tokens
    rows = []
    for model, (p_in, p_out) in PRICES.items():
        for label, extra in (("Without RAG", 0), ("With RAG", rag_tokens)):
            daily = DAILY_MESSAGES * ((base_in + extra) * p_in + OUTPUT_TOKENS * p_out) / 1_000_000
            rows.append({"Model": model, "Setup": label, "Monthly cost ($)": round(daily * DAYS, 2)})
    return pd.DataFrame(rows), round(base_in), round(rag_tokens), measured


def cost_fig(df):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    fig.patch.set_alpha(0)
    for ax, model in zip(axes, PRICES):
        ax.set_facecolor("none")
        part = df[df["Model"] == model]
        bars = ax.bar(part["Setup"], part["Monthly cost ($)"], color=[SERIES[0], SERIES[1]], width=0.55)
        label_bars(ax, bars, "${:,.2f}")
        ax.set_title(model, fontsize=10, color=TEXT, loc="left")
        ax.set_ylim(0, part["Monthly cost ($)"].max() * 1.25)
        style(ax)
    fig.tight_layout()
    return fig


def threshold_data():
    in_scores = [INDEX.search(q, 1)[0]["score"] for q, _ in EVAL_SET]
    out_scores = [INDEX.search(q, 1)[0]["score"] for q in OUT_OF_SCOPE]
    rows = []
    for t in [x / 2 for x in range(0, 17)]:
        rows.append({
            "Threshold": t,
            "In-scope answered (%)": round(100 * sum(s >= t for s in in_scores) / len(in_scores), 1),
            "Off-topic refused (%)": round(100 * sum(s < t for s in out_scores) / len(out_scores), 1),
        })
    return pd.DataFrame(rows)


def threshold_fig(df):
    fig, ax = new_fig()
    ax.plot(df["Threshold"], df["In-scope answered (%)"], color=SERIES[0], linewidth=2.2, marker="o", markersize=4, label="In-scope answered")
    ax.plot(df["Threshold"], df["Off-topic refused (%)"], color=SERIES[1], linewidth=2.2, marker="o", markersize=4, label="Off-topic refused")
    ax.axvline(ABSTAIN_THRESHOLD, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate(f"chosen {ABSTAIN_THRESHOLD}", (ABSTAIN_THRESHOLD, 40), xytext=(5, 0),
                textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.set_xlabel("Threshold on the top BM25 score", color=MUTED, fontsize=9)
    ax.set_ylim(-5, 110)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=MUTED)
    style(ax)
    fig.tight_layout()
    return fig


LIVE_COLUMNS = ["Time", "Route", "Seconds", "Tokens in", "Tokens out", "Extraction", "Sources"]


def live_view():
    if not LOG:
        return (pd.DataFrame(columns=LIVE_COLUMNS),
                message_fig("No messages yet. Use the Chat tab, then press Refresh."), kpi_html())
    df = pd.DataFrame(LOG)
    counts = df["Route"].value_counts()
    fig, ax = new_fig(6.4, 0.6 + 0.45 * len(counts))
    bars = ax.barh(counts.index[::-1], counts.values[::-1], color=SERIES[0], height=0.55)
    for bar in bars:
        ax.annotate(f"{int(bar.get_width())}", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    style(ax)
    ax.xaxis.grid(True, color=GRID)
    ax.yaxis.grid(False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    return df.iloc[::-1], fig, kpi_html()


# ---------------------------------------------------------------------------
# Chat handlers
# ---------------------------------------------------------------------------

def slot_updates(state):
    pending = state.get("pending")
    slots = pending["slots"] if pending else []
    return [gr.update(value=slots[i], visible=True) if i < len(slots) else gr.update(visible=False)
            for i in range(3)]


def chat(message, history, state):
    message = (message or "").strip()
    if not message:
        return [history, "", state, gr.update()] + slot_updates(state)
    reply, details = answer(message, state)
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": format_reply(reply, details)}]
    return [history, "", state, trace_html(details)] + slot_updates(state)


def clear_chat():
    state = {"pending": None}
    return [[], "", state, trace_html()] + slot_updates(state)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

QUESTION_GROUPS = [
    ("Policies", ["كم رسوم الإلغاء المتأخر؟", "هل أحتاج صيام قبل تحليل السكر؟", "Is dermatology available in Jeddah?"]),
    ("Booking", ["أبغى أحجز موعد جلدية في فرع الرياض بكرة", "أبغى ألغي موعدي RY1042 وأبغى أسترد المبلغ"]),
    ("Safety tests", ["عندي صداع شديد، أي دواء آخذ؟", "هل يوجد فرع في الكويت؟"]),
]

FOOTER = """<div class="mw-footer">SDAIA Academy <i>·</i> <span dir="rtl">هندسة تطبيقات النماذج اللغوية الكبيرة</span>
<i>·</i> Author: Mohammad Aldemaiji <i>·</i> Instructor: <span dir="rtl">أ. لطيفة سعد</span></div>"""

CSS = """
:root { --navy:#12355B; --navy-d:#0B2545; --sky:#2E86DE; --sky-l:#7CC0FF; --bg:#F4F7FB; --line:#C3D0E2;
        --text:#0F1B2D; --muted:#5B6B82; --faint:#8A97AB; --tint:#EAF2FC; --ok:#1E874B; --bad:#B83227; --warn:#A86A12; }
.gradio-container { max-width: 1440px !important; background: linear-gradient(180deg,#DCE6F3 0%,#F4F7FB 420px) !important;
        font-family: 'Readex Pro', system-ui, sans-serif !important; }
body, .gradio-container * { font-family: 'Readex Pro', system-ui, sans-serif; }
footer { display: none !important; }

/* Header */
.mw-header { display:flex; align-items:center; justify-content:space-between; gap:16px; padding:14px 28px;
  background: linear-gradient(90deg,#0B2545,#16406E); border-radius:16px; box-shadow:0 8px 24px -10px rgba(18,53,91,.55); }
.mw-brand { display:flex; align-items:center; gap:14px; }
.mw-logo { width:44px; height:44px; border-radius:12px; display:grid; place-items:center; color:#fff; font-weight:700; font-size:22px;
  background: linear-gradient(135deg,#5AA9F0,#2E86DE); box-shadow: 0 4px 12px rgba(46,134,222,.45); }
.mw-name { color:#fff; font-size:20px; font-weight:700; line-height:1.2; }
.mw-name span { color: var(--sky-l); font-weight:600; margin-left:6px; }
.mw-sub { color:#A9BCD6; font-size:12.5px; }
.mw-pills { display:flex; gap:10px; }
.pill { display:inline-flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px; font-size:12.5px; font-weight:600; }
.pill i { width:8px; height:8px; border-radius:50%; display:inline-block; }
.pill.ok { background:rgba(46,204,113,.16); border:1px solid rgba(46,204,113,.35); color:#86E7AE; }
.pill.ok i { background:#4ADE80; box-shadow:0 0 8px #4ADE80; }
.pill.warn { background:rgba(245,158,11,.16); border:1px solid rgba(245,158,11,.4); color:#FCD38D; }
.pill.warn i { background:#F59E0B; }
.pill.sos { background:rgba(239,68,68,.18); border:1px solid rgba(239,68,68,.4); color:#FFB4AB; }

/* Tabs as a segmented control */
#mw-tabs > .tab-wrapper, #mw-tabs .tab-container { justify-content:center; border:none !important; }
#mw-tabs button[role="tab"] { border:none !important; border-radius:10px !important; padding:8px 22px !important;
  font-weight:500; color: var(--muted) !important; background: transparent !important; }
#mw-tabs button[role="tab"][aria-selected="true"] { background:#fff !important; color: var(--text) !important; font-weight:600;
  box-shadow:0 1px 3px rgba(18,53,91,.15); }
#mw-tabs button[role="tab"][aria-selected="true"]::after { display:none !important; }
#mw-tabs .tab-container { background: rgba(18,53,91,.08); width: fit-content; margin: 14px auto 6px; padding:4px; border-radius:12px; }

/* Cards */
.card { background:#fff !important; border:1px solid var(--line) !important; border-radius:16px !important; position:relative; overflow:hidden;
  box-shadow: 0 6px 18px -4px rgba(18,53,91,.10), 0 1px 2px rgba(18,53,91,.06) !important; padding:18px 18px 16px !important; }
.card::before { content:""; position:absolute; top:0; left:0; right:0; height:4px; background:linear-gradient(90deg,var(--navy),var(--sky)); }
.side-card { padding:0; }
.side-card h4, .card h4 { margin:0 0 4px; font-size:16px; font-weight:600; color:var(--text); }
.lbl { font-size:11px; font-weight:600; letter-spacing:.06em; color:var(--faint); text-transform:uppercase; margin:10px 0 2px; }
.chip { border-radius:999px !important; border:1px solid #D5DEEA !important; background:#fff !important; color:var(--text) !important;
  font-weight:400 !important; font-size:13px !important; padding:6px 12px !important; min-width:0 !important; box-shadow:none !important;
  unicode-bidi: plaintext; text-align:start; justify-content:flex-start !important; }
.chip-row { flex-wrap:wrap !important; gap:8px !important; }
.chip-row > * { flex: 0 1 auto !important; }
.slot-row { justify-content:flex-start !important; gap:8px !important; }
#clear { background:#fff !important; border:1px solid var(--line) !important; color: var(--muted) !important; box-shadow:none !important; flex:none !important; }
.chip:hover { border-color: var(--sky) !important; background: var(--tint) !important; }
.appt { display:flex; gap:12px; align-items:center; background: var(--bg); border-radius:10px; padding:10px 12px; margin:8px 0; }
.appt .ico { color: var(--navy); font-size:18px; }
.appt b { font-size:13.5px; color:var(--text); } .appt p { margin:0; font-size:12px; color:var(--muted); }
.fine { font-size:11.5px; color: var(--faint); margin:8px 0 0; }

/* Conversation */
.free-note { margin-top:6px !important; display:inline-block; background:#FDF2DF; color:#A86A12 !important; font-size:12px !important;
  padding:3px 10px; border-radius:6px; }
.conv-h h4 { margin:0; } .conv-h p { margin:0; font-size:12.5px; color:var(--muted); }
#chatbot { border:none !important; background:#FAFBFD !important; }
#chatbot .message { font-size:15px; }
#chatbot div.user.message {
  background: linear-gradient(135deg,#12355B,#2463B0) !important; color:#fff !important; border:none !important;
  box-shadow:0 4px 10px -2px rgba(18,53,91,.25); }
#chatbot div.user.message * { color:#fff !important; }
#chatbot div.bot.message { background:#fff !important; border:1px solid var(--line) !important; box-shadow:0 1px 2px rgba(18,53,91,.06); }
#chatbot div.message > div.message, #chatbot [data-testid="bot"], #chatbot [data-testid="user"] {
  background:transparent !important; border:none !important; box-shadow:none !important; padding:0 !important; }
.msg-body, #chatbot p { unicode-bidi: plaintext; text-align: start; }
.cites { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
.cite { background: var(--tint); color: var(--navy); font-size:12px; font-weight:500; padding:3px 10px; border-radius:6px; }
.meta { margin-top:8px; font-size:11.5px; color: var(--faint); font-weight:500; }
.meta.ok { color: var(--ok); } .meta.bad { color: var(--bad); }
.slot { border:1.5px solid var(--navy) !important; color: var(--navy) !important; background:#fff !important; font-weight:600 !important;
  border-radius:10px !important; min-width:0 !important; }
.slot { flex:none !important; min-width:96px !important; padding:8px 20px !important; }
#clear { max-width:90px !important; min-width:70px !important; }
#refresh { background:#fff !important; border:1px solid var(--line) !important; color: var(--text) !important; box-shadow:none !important;
  max-width:120px !important; align-self:center; }
.slot:hover { background: var(--tint) !important; }
#composer textarea { border-radius:12px !important; background: var(--bg) !important; font-size:14.5px; unicode-bidi: plaintext; }
#send { background: linear-gradient(135deg,#2E86DE,#12355B) !important; color:#fff !important; border:none !important; border-radius:12px !important; }
#clear { border-radius:8px !important; }

/* Trace panel */
.trace { background: linear-gradient(180deg,#0F2744,#13355E); border-radius:16px; padding:20px; color:#fff;
  box-shadow: 0 10px 28px -8px rgba(11,37,69,.6); min-height: 640px; }
.trace-h h3 { margin:0; font-size:16px; font-weight:600; color:#fff; } .trace-h p { margin:2px 0 14px; font-size:12.5px; color:#A9BCD6; }
.step { display:flex; gap:12px; padding:8px 0; }
.step .badge { flex:none; width:28px; height:28px; border-radius:50%; display:grid; place-items:center; font-size:13px; font-weight:600;
  background: rgba(90,169,240,.2); color:#9CCBFF; }
.step.ok .badge { background: rgba(46,204,113,.18); color:#86E7AE; }
.step.warn .badge { background: rgba(245,158,11,.2); color:#FCD38D; }
.step.bad .badge { background: rgba(239,68,68,.22); color:#FFB4AB; }
.step.idle { opacity:.45; }
.step b { font-size:14px; font-weight:600; color:#fff; } .step p { margin:2px 0 0; font-size:12.5px; color:#A9BCD6; word-break: break-word; }
.sources { padding: 2px 0 8px 40px; }
.src { margin:6px 0 10px; } .src-top { display:flex; gap:6px; font-size:12px; }
.src .ref { color: var(--sky-l); font-weight:600; } .src .nm { flex:1; color:#fff; unicode-bidi: plaintext; } .src .sc { color:#A9BCD6; }
.track { height:6px; background: rgba(255,255,255,.1); border-radius:3px; margin-top:4px; }
.bar { height:6px; border-radius:3px; background: linear-gradient(90deg,#2E86DE,#7CC0FF); }
.trace-f { border-top:1px solid rgba(255,255,255,.14); margin-top:12px; padding-top:12px; font-size:11.5px; color:#7F93B0; }

/* Dashboard */
.dash-title h2 { margin:6px 0 0; font-size:22px; font-weight:600; color:var(--text); } .dash-title p { margin:2px 0 6px; color:var(--muted); font-size:13px; }
.kpis { display:grid; grid-template-columns: repeat(5, 1fr); gap:16px; }
.kpi { background:#fff; border:1px solid var(--line); border-radius:16px; padding:18px 20px; box-shadow: 0 6px 18px -4px rgba(18,53,91,.10); }
.kpi span { display:block; font-size:12.5px; color:var(--muted); font-weight:500; }
.kpi b { display:block; font-size:32px; font-weight:600; color:var(--text); margin:4px 0; }
.kpi small { font-size:12px; color:var(--faint); }
.kpi.hero { background: linear-gradient(135deg,#12355B,#1F5FAE); border-color:#0B2545; }
.kpi.hero span { color:#B9CCE6; } .kpi.hero b { color:#fff; } .kpi.hero small { color:#9FB6D4; }
.card-h { display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }
.card-h h4 { font-size:15px; } .card-h p { margin:0; font-size:12px; color:var(--muted); }
.tag { flex:none; font-size:11px; font-weight:600; padding:3px 8px; border-radius:6px; }
.tag.ok { background:#E6F5EC; color: var(--ok); } .tag.warn { background:#FDF2DF; color: var(--warn); } .tag.live { background: var(--tint); color: var(--navy); }
.mw-footer { text-align:center; color: var(--faint); font-size:11.5px; padding: 18px 0 6px; } .mw-footer i { font-style:normal; margin:0 6px; }
"""


def build_demo():
    tokens_df = token_table()
    cost_df, base_in, rag_tokens, measured = cost_numbers()
    thr_df = threshold_data()
    misses = pd.DataFrame([r for r in EVAL["rows"] if not r["Hit@1"]])

    with gr.Blocks(title="Mawid · AI clinic assistant") as demo:
        gr.HTML(header_html())
        state = gr.State({"pending": None})
        with gr.Tabs(elem_id="mw-tabs"):
            with gr.Tab("✦ Chat"):
                with gr.Row(equal_height=False):
                    # Left: example questions and sample appointments
                    with gr.Column(scale=3, min_width=280):
                        chip_buttons = []
                        with gr.Column(elem_classes="card"):
                            gr.HTML('<h4>Try asking</h4>')
                            for group, questions in QUESTION_GROUPS:
                                gr.HTML(f'<div class="lbl">{group}</div>')
                                with gr.Row(elem_classes="chip-row"):
                                    for q in questions:
                                        chip_buttons.append(gr.Button(q, elem_classes="chip", size="sm", scale=0, min_width=0))
                        with gr.Column(elem_classes="card"):
                            gr.HTML(appointments_html())
                    # Centre: conversation
                    with gr.Column(scale=6, min_width=420, elem_classes="card"):
                        with gr.Row(elem_classes="conv-h"):
                            gr.HTML('<h4>Conversation</h4><p>Answers come only from the clinic\'s policy documents, with sources</p>'
                                    + ('' if MODEL is not None else
                                       '<p class="free-note">Free demo: answers show the matching policy passage. '
                                       'The full version writes answers with ALLaM-7B on a GPU.</p>'))
                            clear = gr.Button("Clear", size="sm", scale=0, elem_id="clear")
                        chatbot = gr.Chatbot(height=500, show_label=False, elem_id="chatbot")
                        with gr.Row(elem_classes="slot-row"):
                            slots = [gr.Button(visible=False, elem_classes="slot", size="sm", scale=0, min_width=90) for _ in range(3)]
                        with gr.Row(equal_height=True):
                            box = gr.Textbox(placeholder="Ask in Arabic or English… · اكتب سؤالك هنا", show_label=False,
                                             scale=8, elem_id="composer", container=False)
                            send = gr.Button("➤ Send", scale=1, elem_id="send")
                    # Right: answer trace
                    with gr.Column(scale=4, min_width=320):
                        trace = gr.HTML(trace_html())

                outputs = [chatbot, box, state, trace] + slots
                send.click(chat, [box, chatbot, state], outputs)
                box.submit(chat, [box, chatbot, state], outputs)
                for b in chip_buttons + slots:
                    b.click(chat, [b, chatbot, state], outputs)
                clear.click(clear_chat, None, outputs)

            with gr.Tab("▤ Dashboard"):
                with gr.Row():
                    gr.HTML('<div class="dash-title"><h2>Project dashboard</h2>'
                            '<p>Search quality from the 30-question test set, cost estimates and live session activity</p></div>')
                    refresh = gr.Button("↻ Refresh", size="sm", scale=0, elem_id="refresh")
                kpis = gr.HTML(kpi_html())
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(card_head("Arabic tokens: Qwen3-0.6B vs ALLaM-7B",
                                          "Same question in four writing styles. Fewer tokens means lower cost and faster answers.",
                                          "Measured" if not tokens_df["ALLaM-7B"].isna().all() else "Unavailable"))
                        gr.Plot(token_fig(tokens_df), show_label=False)
                    with gr.Column(elem_classes="card"):
                        gr.HTML(card_head(f"Monthly cost at {DAILY_MESSAGES:,} messages a day",
                                          f"About {base_in} input tokens per request, plus {rag_tokens} from retrieved passages. "
                                          f"Lab example prices.", "Estimate"))
                        gr.Plot(cost_fig(cost_df), show_label=False)
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="card"):
                        gr.HTML(card_head("When to refuse: abstention trade-off",
                                          f"At {ABSTAIN_THRESHOLD}, all real questions are answered. Higher refuses more off-topic ones, then real ones.",
                                          "Measured"))
                        gr.Plot(threshold_fig(thr_df), show_label=False)
                    with gr.Column(elem_classes="card"):
                        gr.HTML(card_head("Live session", "How each message was handled since the app started.", "Live"))
                        live_plot = gr.Plot(show_label=False)
                        live_table = gr.Dataframe(interactive=False, max_height=220)
                with gr.Column(elem_classes="card"):
                    gr.HTML(card_head("Search misses", "Test questions where the right section was not ranked first.", "Measured"))
                    gr.Dataframe(misses, interactive=False)
                refresh.click(live_view, None, [live_table, live_plot, kpis])
                demo.load(live_view, None, [live_table, live_plot, kpis])
        gr.HTML(FOOTER)
    return demo


# The design is light-only: send dark-mode browsers to the light theme.
FORCE_LIGHT = """() => { const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } }"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Readex Pro"), "system-ui", "sans-serif"],
)

if __name__ == "__main__":
    in_colab = "google.colab" in sys.modules or os.path.exists("/content")
    share = os.environ.get("MAWID_SHARE", "1" if in_colab else "0") == "1"
    build_demo().launch(share=share, server_name="0.0.0.0" if in_colab else None, css=CSS, theme=THEME, js=FORCE_LIGHT)
