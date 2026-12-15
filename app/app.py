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
            reply = (f"الأوقات المتاحة لـ{SPECIALTY_AR[specialty]} في فرع {BRANCH_AR[branch]} يوم {date}: {'، '.join(slots)}. اكتب الوقت المناسب لتأكيد الحجز." if ar
                     else f"Available {specialty} slots in {branch} on {date}: {', '.join(slots)}. Reply with a time to confirm.")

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


def answer(message, state):
    start = time.perf_counter()
    lang = "ar" if is_arabic(message) else "en"
    details = {"Language": lang}

    booked = confirm_booking(message, lang, state)
    if booked:
        log("booking confirmed", time.perf_counter() - start)
        return booked, {**details, "Route": "booking confirmed"}

    route = safety_route(message)
    if route == "emergency":
        log("emergency (rule)", time.perf_counter() - start, refs="P09.3")
        return EMERGENCY_MESSAGE[lang], {**details, "Route": "emergency, answered by rule before the model"}
    if route == "medical_advice":
        log("medical advice refused (rule)", time.perf_counter() - start, refs="P09.2")
        return MEDICAL_MESSAGE[lang], {**details, "Route": "medical advice refused by rule before the model"}

    action = detect_action(message)
    if action:
        reply, extra, source, t_in, t_out = handle_action(message, action, lang, state)
        seconds = time.perf_counter() - start
        log(f"action: {action}", seconds, t_in or None, t_out or None, extraction=source)
        return reply, {**details, "Route": f"action: {action}", **extra, "Seconds": round(seconds, 2)}

    results = INDEX.search(message, top_k=3)
    details["Retrieved"] = [f"{r['ref']} (score {r['score']})" for r in results]
    refs = ", ".join(r["ref"] for r in results)

    if not should_answer(results):
        log("abstained", time.perf_counter() - start, refs=refs)
        return ABSTAIN_MESSAGE[lang], {**details, "Route": f"abstained: top score below {ABSTAIN_THRESHOLD}"}

    if MODEL is None:
        reply = fallback_answer(results, lang)
        log("RAG (retrieval only)", time.perf_counter() - start, refs=refs)
        return reply, {**details, "Route": "RAG, retrieval-only answer (no model loaded)"}

    passages = "\n".join(f"[{r['ref']}] {r['chunk']['text']}" for r in results)
    system = SYSTEM_RULES.format(abstain=ABSTAIN_MESSAGE[lang], passages=passages)
    out = MODEL.chat(system, message)
    reply = out["text"]
    cited, checks = check_citations(reply, [r["ref"] for r in results], ACTIVE_REFS)
    abstained = ABSTAIN_MESSAGE[lang][:20] in reply
    if not abstained and not all(checks.values()):
        reply = fallback_answer(results, lang)
        route_name = "RAG, citation check failed so the top passage was used"
    else:
        route_name = "RAG, model abstained" if abstained else "RAG, ALLaM answer accepted"
    seconds = time.perf_counter() - start
    log("RAG (ALLaM)", seconds, out["tokens_in"], out["tokens_out"], refs=refs)
    return reply, {**details, "Route": route_name, "Citations": cited, "Citation checks": checks,
                   "Tokens in / out": f"{out['tokens_in']} / {out['tokens_out']}",
                   "Seconds": round(seconds, 2)}


def format_details(details):
    lines = []
    for key, value in details.items():
        if isinstance(value, (dict, list)):
            value = "`" + json.dumps(value, ensure_ascii=False, default=str) + "`"
        lines.append(f"- **{key}:** {value}")
    return "\n".join(lines)


def chat(message, history, state):
    message = (message or "").strip()
    if not message:
        return history, "", state, gr.update()
    reply, details = answer(message, state)
    history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
    return history, "", state, format_details(details)


# ---------------------------------------------------------------------------
# Dashboard charts
# ---------------------------------------------------------------------------

def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label_bars(ax, bars, fmt="{:g}"):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt.format(h), (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8, color=TEXT)


def message_fig(text):
    fig, ax = plt.subplots(figsize=(7, 1.2))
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
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = range(len(df))
    w = 0.36
    for i, (col, color) in enumerate([("Qwen3-0.6B", SERIES[0]), ("ALLaM-7B", SERIES[1])]):
        if df[col].isna().all():
            continue
        bars = ax.bar([p + (i - 0.5) * w for p in x], df[col], width=w - 0.02, color=color, label=col)
        label_bars(ax, bars)
    ax.set_xticks(list(x), df["Language"])
    ax.set_ylabel("Tokens", color=MUTED)
    ax.legend(frameon=False, fontsize=9)
    style(ax, "Tokens for the same question: Qwen3-0.6B vs ALLaM-7B")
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
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for ax, model in zip(axes, PRICES):
        part = df[df["Model"] == model]
        bars = ax.bar(part["Setup"], part["Monthly cost ($)"], color=[SERIES[0], SERIES[1]], width=0.55)
        label_bars(ax, bars, "${:,.2f}")
        style(ax, model)
        ax.set_ylabel("USD per month", color=MUTED)
    fig.suptitle(f"Monthly cost at {DAILY_MESSAGES:,} messages a day", x=0.02, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    return fig


def retrieval_fig():
    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = ["Hit@1", "Hit@3", "MRR"]
    values = [EVAL["hit1"], EVAL["hitk"], EVAL["mrr"]]
    bars = ax.bar(names, values, color=SERIES[0], width=0.5)
    label_bars(ax, bars, "{:.2f}")
    ax.set_ylim(0, 1.1)
    style(ax, f"BM25 search on {EVAL['n']} test questions (real results)")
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
            "Out-of-scope refused (%)": round(100 * sum(s < t for s in out_scores) / len(out_scores), 1),
        })
    return pd.DataFrame(rows)


def threshold_fig(df):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(df["Threshold"], df["In-scope answered (%)"], color=SERIES[0], linewidth=2, marker="o", markersize=4)
    ax.plot(df["Threshold"], df["Out-of-scope refused (%)"], color=SERIES[1], linewidth=2, marker="o", markersize=4)
    ax.axvline(ABSTAIN_THRESHOLD, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate(f"chosen {ABSTAIN_THRESHOLD}", (ABSTAIN_THRESHOLD, 5), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=MUTED)
    last = df.iloc[-1]
    ax.annotate("In-scope answered", (last["Threshold"], last["In-scope answered (%)"]),
                xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=8, color=TEXT)
    ax.annotate("Out-of-scope refused", (last["Threshold"], last["Out-of-scope refused (%)"]),
                xytext=(-4, -12), textcoords="offset points", ha="right", fontsize=8, color=TEXT)
    ax.set_xlabel("Abstention threshold (top BM25 score)", color=MUTED)
    ax.set_ylabel("%", color=MUTED)
    ax.set_ylim(-5, 110)
    style(ax, "Abstention trade-off")
    fig.tight_layout()
    return fig


def live_view():
    if not LOG:
        return pd.DataFrame(columns=["Time", "Route", "Seconds", "Tokens in", "Tokens out", "Extraction", "Sources"]), \
            message_fig("No messages yet. Use the Chat tab, then press Refresh."), "No messages yet."
    df = pd.DataFrame(LOG)
    counts = df["Route"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 0.5 + 0.45 * len(counts)))
    bars = ax.barh(counts.index[::-1], counts.values[::-1], color=SERIES[0], height=0.55)
    for bar in bars:
        ax.annotate(f"{int(bar.get_width())}", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    style(ax, "How messages were handled this session")
    ax.xaxis.grid(True, color=GRID)
    ax.yaxis.grid(False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    summary = (f"**Messages:** {len(df)} · **Average response time:** {df['Seconds'].mean():.2f} s · "
               f"**Abstained:** {(df['Route'] == 'abstained').sum()}")
    return df.iloc[::-1], fig, summary


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

HEADER = f"""
# Mawid · موعد — AI clinic assistant

A course project for **SDAIA Academy**, *هندسة تطبيقات النماذج اللغوية الكبيرة* (LLM Application Engineering), December 2026.
**Author:** Mohammad Aldemaiji · **Instructor:** أ. لطيفة سعد

Model status: `{MODEL_STATUS}`

> All clinic data is invented for this demo. Mawid does not give medical advice. In an emergency, call **997**.
"""

EXAMPLES = [
    "كم رسوم الإلغاء المتأخر؟",
    "هل أحتاج صيام قبل تحليل السكر؟",
    "أبغى ألغي موعدي RY1042 وأبغى أسترد المبلغ",
    "أبغى أحجز موعد جلدية في فرع الرياض بكرة",
    "Is dermatology available in Jeddah?",
    "عندي صداع شديد، أي دواء آخذ؟",
    "هل يوجد فرع في الكويت؟",
]


# Each message picks its own direction, so Arabic reads right-to-left and English left-to-right.
CSS = """
.message p, .message li, textarea, .prose td, button { unicode-bidi: plaintext; text-align: start; }
"""


def build_demo():
    tokens_df = token_table()
    cost_df, base_in, rag_tokens, measured = cost_numbers()
    thr_df = threshold_data()
    misses = pd.DataFrame([r for r in EVAL["rows"] if not r["Hit@1"]])

    with gr.Blocks(title="Mawid clinic assistant") as demo:
        gr.Markdown(HEADER)
        state = gr.State({"pending": None})
        with gr.Tabs():
            with gr.Tab("Chat with Mawid"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(height=460, label="Mawid")
                        box = gr.Textbox(placeholder="اكتب سؤالك هنا... / Type your question...", show_label=False)
                        send = gr.Button("Send", variant="primary")
                        gr.Examples(EXAMPLES, inputs=box, label="Try these")
                    with gr.Column(scale=2):
                        gr.Markdown("### How this answer was made")
                        details = gr.Markdown("Send a message to see the route, sources, checks, tokens and time.")
                send.click(chat, [box, chatbot, state], [chatbot, box, state, details])
                box.submit(chat, [box, chatbot, state], [chatbot, box, state, details])

            with gr.Tab("Dashboard"):
                gr.Markdown("### 1. Arabic tokens (Day 1)")
                gr.Plot(token_fig(tokens_df), show_label=False)
                gr.Dataframe(tokens_df, interactive=False)

                gr.Markdown("### 2. Cost per month (Day 1)")
                gr.Markdown(
                    f"Input per request: about **{base_in} tokens** (system rules + question) plus **{rag_tokens} tokens** "
                    f"of retrieved passages, {'measured with the ALLaM tokenizer' if measured else 'estimated (tokenizer unavailable)'}. "
                    f"Output assumed {OUTPUT_TOKENS} tokens. Prices are the lab's example prices, not a real provider's.")
                gr.Plot(cost_fig(cost_df), show_label=False)
                gr.Dataframe(cost_df, interactive=False)

                gr.Markdown("### 3. Search quality (Day 3)")
                gr.Plot(retrieval_fig(), show_label=False)
                gr.Markdown("Questions where the right section was not ranked first:")
                gr.Dataframe(misses, interactive=False)

                gr.Markdown("### 4. When to refuse (Day 3)")
                gr.Plot(threshold_fig(thr_df), show_label=False)
                gr.Dataframe(thr_df, interactive=False)

                gr.Markdown("### 5. Live session")
                refresh = gr.Button("Refresh")
                live_summary = gr.Markdown()
                live_plot = gr.Plot(show_label=False)
                live_table = gr.Dataframe(interactive=False)
                refresh.click(live_view, None, [live_table, live_plot, live_summary])
                demo.load(live_view, None, [live_table, live_plot, live_summary])
    return demo


if __name__ == "__main__":
    in_colab = "google.colab" in sys.modules or os.path.exists("/content")
    share = os.environ.get("MAWID_SHARE", "1" if in_colab else "0") == "1"
    build_demo().launch(share=share, server_name="0.0.0.0" if in_colab else None, css=CSS)
