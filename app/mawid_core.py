"""Mawid core: Arabic normalisation, policy loading, BM25 search,
abstention, citation checks, safety routing and the request schema.

Everything here runs on CPU without a language model.
"""

import datetime as dt
import math
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "clinic_policies.md"


# ---------------------------------------------------------------------------
# Arabic normalisation (Day 3, Lab 1, Code 1)
# ---------------------------------------------------------------------------

def normalise(text):
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = re.sub(r"[ً-ْـ]", "", text)
    text = re.sub("[أإآ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text.lower()


def is_arabic(text):
    return bool(re.search(r"[؀-ۿ]", text))


# ---------------------------------------------------------------------------
# Load the policy document into section chunks (Day 3, Lab 1, Code 2)
# ---------------------------------------------------------------------------

def load_policies(path=DATA_PATH):
    pages = []
    page = None
    section = None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("# "):
            ref, en, ar = [p.strip() for p in line[2:].split("|")]
            page = {"page": ref, "title": {"en": en, "ar": ar}, "sections": []}
            pages.append(page)
        elif line.startswith("## "):
            ref, en, ar = [p.strip() for p in line[3:].split("|")]
            section = {"ref": ref, "heading": {"en": en, "ar": ar}, "text": {}}
            page["sections"].append(section)
        elif line.startswith("EN:"):
            section["text"]["en"] = line[3:].strip()
        elif line.startswith("AR:"):
            section["text"]["ar"] = line[3:].strip()
    return pages


def build_chunks(pages):
    chunks = []
    for p in pages:
        for s in p["sections"]:
            for lang in ("en", "ar"):
                chunks.append({
                    "ref": s["ref"],
                    "page": p["page"],
                    "lang": lang,
                    "status": "in force",
                    "heading": s["heading"][lang],
                    "body": s["text"][lang],
                    "text": p["title"][lang] + ". " + s["heading"][lang] + ". " + s["text"][lang],
                })
    return chunks


# ---------------------------------------------------------------------------
# BM25 keyword search (Day 3, Lab 2, Code 2), adapted for Arabic
# ---------------------------------------------------------------------------

STOPWORDS = {
    # English
    "a", "an", "the", "is", "are", "am", "be", "do", "does", "did", "i", "my", "me",
    "you", "your", "we", "our", "it", "its", "of", "to", "in", "on", "at", "for",
    "and", "or", "if", "can", "could", "what", "how", "when", "which", "who",
    "there", "this", "that", "with", "before", "after", "up", "any", "should",
    "will", "would", "much", "many",
    # Arabic (after normalisation)
    "هل", "كم", "ما", "ماذا", "متي", "كيف", "اين", "من", "في", "عن", "علي", "الي",
    "او", "و", "لا", "ان", "انا", "هي", "هو", "هذا", "هذه", "ذلك", "يوجد", "لكم",
    "لدي", "عندي", "ابغي", "ابي", "اريد", "معي", "قبل", "بعد", "مع", "كل",
}

ARABIC_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال")
ARABIC_SUFFIXES = ("كم", "ها", "نا", "ي", "ه", "ك")


def light_stem(word):
    """Strip one common prefix and one pronoun suffix from an Arabic word.

    Runs before alef normalisation, so "إلغاء" (no prefix) is not confused
    with "الغاء" (the prefix "ال" + "غاء").
    """
    for prefix in ARABIC_PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            word = word[len(prefix):]
            break
    for suffix in ARABIC_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[:-len(suffix)]
            break
    return word


def tokenize(text):
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    out = []
    for w in re.findall(r"\w+", text):
        if re.search(r"[\u0600-\u06FF]", w):
            w = light_stem(w)
        w = normalise(w)
        if w not in STOPWORDS:
            out.append(w)
    return out


class BM25Index:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(c["text"]) for c in chunks]
        self.N = len(self.tokens)
        self.avgdl = sum(len(d) for d in self.tokens) / self.N
        self.df = {}
        for doc in self.tokens:
            for w in set(doc):
                self.df[w] = self.df.get(w, 0) + 1

    def _score(self, query, doc):
        score = 0.0
        for word in query:
            tf = doc.count(word)
            if tf == 0:
                continue
            df = self.df.get(word, 0)
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            score += idf * (tf * (self.k1 + 1)) / (
                tf + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
            )
        return score

    def search(self, question, top_k=3):
        """Return the top_k sections, one entry per reference.

        The section's score is its best chunk's score. The chunk shown is in the
        question's language, so an Arabic question gets the Arabic text.
        """
        query = tokenize(question)
        lang = "ar" if is_arabic(question) else "en"
        best = {}
        for chunk, doc in zip(self.chunks, self.tokens):
            s = self._score(query, doc)
            ref = chunk["ref"]
            if ref not in best or s > best[ref]:
                best[ref] = s
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[:top_k]
        by_ref_lang = {(c["ref"], c["lang"]): c for c in self.chunks}
        return [
            {"ref": ref, "score": round(score, 2), "chunk": by_ref_lang[(ref, lang)]}
            for ref, score in ranked
        ]


# ---------------------------------------------------------------------------
# Search evaluation (Day 3, Lab 2, Code 1), now with real search results
# ---------------------------------------------------------------------------

EVAL_SET = [
    ("كم رسوم الإلغاء المتأخر؟", "P03.2"),
    ("كيف أسترد الرسوم المدفوعة مسبقًا؟", "P03.3"),
    ("هل أحتاج صيام قبل تحليل السكر؟", "P05.2"),
    ("كم سعر كشف الجلدية؟", "P02.1"),
    ("Is dermatology available in Jeddah?", "P01.4"),
    ("ما هي ساعات عمل فرع الرياض؟", "P01.1"),
    ("هل تقبلون التأمين الطبي؟", "P04.1"),
    ("ما التعويض إذا طال انتظاري؟", "P06.2"),
    ("What should I do in an emergency?", "P09.3"),
    ("كم يومًا قبل الموعد يمكنني الحجز؟", "P08.1"),
    ("متى يفتح فرع جدة؟", "P01.2"),
    ("What time does the Dammam branch close?", "P01.3"),
    ("كم سعر تحليل صورة الدم؟", "P02.2"),
    ("Can I pay with Apple Pay?", "P02.3"),
    ("هل أستطيع إلغاء موعدي مجانًا؟", "P03.1"),
    ("ماذا أحضر معي للتأمين؟", "P04.2"),
    ("Does the clinic confirm what my insurance covers?", "P04.3"),
    ("كم دقيقة قبل الموعد يجب أن أحضر؟", "P05.1"),
    ("هل يجب أن يرافق ولي الأمر طفلي؟", "P05.3"),
    ("ماذا يحدث إذا تأخرت عن موعدي؟", "P06.1"),
    ("كيف أقدم شكوى؟", "P07.1"),
    ("How long does a refund request for an overcharge take?", "P07.2"),
    ("هل يمكنني تغيير موعدي؟", "P08.2"),
    ("What does the appointment ID RY1042 mean?", "P08.3"),
    ("ماذا يستطيع المساعد أن يفعل؟", "P09.1"),
    ("هل يعطيني المساعد نصيحة عن الأدوية؟", "P09.2"),
    ("How much is an orthopedic consultation?", "P02.1"),
    ("هل يوجد طبيب أسنان في جدة؟", "P01.4"),
    ("How many hours before can I cancel without a fee?", "P03.1"),
    ("كم يستغرق ظهور نتائج التحاليل؟", "P02.2"),
]

OUT_OF_SCOPE = [
    "كم سعر عملية الليزك؟",
    "ما هي ساعات عمل فرع المدينة المنورة؟",
    "هل يوجد فرع في الكويت؟",
    "How much is a flight to Dubai?",
    "Do you sell gym memberships?",
    "من فاز بالمباراة أمس؟",
]


def evaluate_search(index, eval_set=EVAL_SET, k=3):
    h1 = hk = rr = 0
    rows = []
    for question, correct in eval_set:
        results = [r["ref"] for r in index.search(question, top_k=k)]
        hit1 = correct in results[:1]
        hitk = correct in results[:k]
        h1 += hit1
        hk += hitk
        if hitk:
            rr += 1 / (results.index(correct) + 1)
        rows.append({
            "Question": question, "Correct": correct,
            "Retrieved": ", ".join(results), "Hit@1": hit1, f"Hit@{k}": hitk,
        })
    n = len(eval_set)
    return {"n": n, "hit1": h1 / n, "hitk": hk / n, "mrr": rr / n, "rows": rows}


# ---------------------------------------------------------------------------
# Abstention (Day 3, Lab 3-4, Code 3)
# ---------------------------------------------------------------------------

ABSTAIN_THRESHOLD = 3.0   # tuned on EVAL_SET vs OUT_OF_SCOPE, see notebook cell 8

ABSTAIN_MESSAGE = {
    "ar": "عذرًا، هذه المعلومة غير متوفرة لدي. يمكنك التواصل مع استقبال أقرب فرع.",
    "en": "Sorry, I don't have that information. Please contact the reception of your nearest branch.",
}


def should_answer(results, threshold=ABSTAIN_THRESHOLD):
    return bool(results) and results[0]["score"] >= threshold


# ---------------------------------------------------------------------------
# Citation checker (Day 3, Lab 3-4, Code 2)
# ---------------------------------------------------------------------------

def check_citations(answer, given_refs, active_refs):
    cited = re.findall(r"\[(P\d{2}\.\d)\]", answer)
    checks = {
        "Cited": bool(cited),
        "Given": bool(cited) and all(r in given_refs for r in cited),
        "In Force": bool(cited) and all(r in active_refs for r in cited),
    }
    return cited, checks


# ---------------------------------------------------------------------------
# Safety routing: handled before the model, so it never depends on generation
# ---------------------------------------------------------------------------

EMERGENCY_WORDS = [
    "طوارئ", "طارئ", "اسعاف", "نزيف", "الم في الصدر", "الم بالصدر", "اغماء", "لا استطيع التنفس",
    "emergency", "ambulance", "bleeding", "chest pain", "can't breathe", "cannot breathe", "unconscious",
]
MEDICAL_WORDS = [
    "دواء", "ادويه", "علاج", "اعراض", "تشخيص", "مسكن", "حبوب", "جرعه", "صداع", "حراره",
    "medicine", "medication", "drug", "dose", "dosage", "diagnose", "diagnosis", "symptom",
    "treatment", "painkiller", "headache", "fever",
]
# Questions about the assistant's own limits are policy questions, not medical ones.
ABOUT_ASSISTANT = ["المساعد", "assistant"]

EMERGENCY_MESSAGE = {
    "ar": "إذا كانت حالة طارئة، اتصل بالرقم 997 فورًا أو توجه إلى أقرب قسم طوارئ. لا تستخدم المحادثة للحالات الطارئة. [P09.3]",
    "en": "If this is an emergency, call 997 now or go to the nearest emergency department. Do not use this chat for emergencies. [P09.3]",
}
MEDICAL_MESSAGE = {
    "ar": "لا أستطيع تقديم نصائح طبية أو تشخيص. يمكنني حجز موعد لك مع طبيب. [P09.2]",
    "en": "I can't give medical advice or diagnoses. I can book an appointment for you with a doctor. [P09.2]",
}


def safety_route(message):
    text = normalise(message)
    if any(w in text for w in EMERGENCY_WORDS):
        return "emergency"
    if any(w in text for w in ABOUT_ASSISTANT):
        return None
    if any(w in text for w in MEDICAL_WORDS):
        return "medical_advice"
    return None


# ---------------------------------------------------------------------------
# Request schema (Day 2, Lab 1, Code 1)
# ---------------------------------------------------------------------------

REQUEST_TYPES = (
    "book", "cancel", "reschedule", "price", "hours",
    "insurance", "complaint", "medical_advice", "other",
)


class PatientMessage(BaseModel):
    appointment_id: str | None = Field(default=None, pattern=r"^(RY|JD|DM)[0-9]{4}$")
    date: dt.date | None = None
    request_type: Literal[REQUEST_TYPES]
    refund_requested: bool


ACTION_WORDS = {
    "cancel": ["الغي", "الغاء", "cancel"],
    "reschedule": ["اغير", "تغيير", "اجل", "reschedule", "change my appointment", "move my appointment"],
    "book": ["احجز", "حجز", "book", "appointment for"],
}


def detect_action(message):
    """Cheap keyword check: is this a booking action and not an information question?"""
    text = normalise(message)
    question_words = ["كيف", "هل", "كم", "متي", "how", "can i", "what", "when", "is it"]
    if any(text.startswith(q) or f" {q} " in f" {text} " for q in question_words):
        if not re.search(r"(RY|JD|DM)[0-9]{4}", message.upper()):
            return None
    for action, words in ACTION_WORDS.items():
        if any(w in text for w in words):
            return action
    return None


# Sample appointments for the demo (invented data)
APPOINTMENTS = {
    "RY1042": {"branch": "Riyadh", "specialty": "Dermatology", "date": "2026-12-20", "time": "09:00"},
    "JD2031": {"branch": "Jeddah", "specialty": "Dentistry", "date": "2026-12-21", "time": "11:00"},
    "DM5507": {"branch": "Dammam", "specialty": "Orthopedics", "date": "2026-12-22", "time": "16:00"},
}


def extract_rule_based(message, today):
    """Fallback extractor used when the model's JSON is invalid twice."""
    text = normalise(message)
    m = re.search(r"(RY|JD|DM)\s?([0-9]{4})", text.upper())
    appointment_id = (m.group(1) + m.group(2)) if m else None
    date = None
    if "بكره" in text or "tomorrow" in text:
        date = (today + dt.timedelta(days=1)).isoformat()
    elif "اليوم" in text or "today" in text:
        date = today.isoformat()
    refund = any(w in text for w in ["استرد", "استرجاع", "refund"])
    return {
        "appointment_id": appointment_id,
        "date": date,
        "request_type": detect_action(message) or "other",
        "refund_requested": refund,
    }
