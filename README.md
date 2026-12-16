# Mawid · موعد — AI clinic assistant

[![Open the live demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mohammad-Aldemaiji/mawid-clinic-assistant/blob/main/notebooks/run_demo_colab.ipynb)

[![Open the free demo on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/MohammadAD04/mawid-clinic-assistant)

**🩺 [Free demo, no setup](https://huggingface.co/spaces/MohammadAD04/mawid-clinic-assistant)**: opens straight in the browser (retrieval-only answers on a free CPU).

**▶ [Full ALLaM version in Colab](https://colab.research.google.com/github/Mohammad-Aldemaiji/mawid-clinic-assistant/blob/main/notebooks/run_demo_colab.ipynb)**:
opens in Google Colab. Choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*, and open the
`gradio.live` link it prints (chat + dashboard).

An Arabic-first assistant for a clinic network. It answers questions about prices, hours, insurance and clinic
policies from a policy document, with citations. It handles booking, cancelling and rescheduling, refuses medical
advice, and sends emergencies to 997. It runs on **ALLaM-7B-Instruct**, with a live dashboard.

**Course project · SDAIA Academy**
Course: *هندسة تطبيقات النماذج اللغوية الكبيرة* (LLM Application Engineering), December 2026
Author: **Mohammad Aldemaiji**
Instructor: **أ. لطيفة سعد**

> This is a student project built during an SDAIA Academy course. It is not an official SDAIA product.
> All clinic data (branches, prices, policies, appointments) is invented. Mawid does not give medical advice.

---

## What it does

Every message goes through the same pipeline:

```
patient message
   │
   ├─ 1. Safety rules ──────── emergency → "call 997" · medication/diagnosis → refuse and offer a booking
   │                            (rules run before the model, so safety never depends on generation)
   ├─ 2. Booking actions ───── ALLaM extracts JSON → validated by a Pydantic schema → one repair attempt
   │                            → rule-based fallback → cancel / reschedule / book against sample appointments
   ├─ 3. Search ────────────── Arabic normalisation + light stemming → BM25 over 54 bilingual policy chunks
   ├─ 4. Abstention ────────── top score below the threshold → "information not available"
   ├─ 5. Answer ────────────── ALLaM answers only from the top 3 passages, citing [P03.2]-style references
   └─ 6. Citation check ────── citation missing or not from the given passages → fall back to the top passage
```

The **dashboard** shows Arabic vs English token counts (Qwen3-0.6B vs ALLaM-7B), monthly cost with and without RAG,
search quality, the abstention trade-off, and live statistics for the current session.

## Results

Measured on 30 test questions (21 Arabic, 9 English), with real BM25 search over the policy document:

| Metric | Score |
|---|---|
| Hit@1 (right section ranked first) | **0.87** |
| Hit@3 (right section in the top 3) | **0.97** |
| MRR | **0.91** |

Abstention, at a threshold of 3.0: all 30 in-scope questions are answered, and 4 of 6 out-of-scope questions are
refused. The two that get through ("Madinah branch hours", "a branch in Kuwait") share words like *branch* and
*hours* with real sections. Keyword scores alone can't catch them, so the model's "answer only from the passages"
rule has to. Raising the threshold to 5.0 refuses all 6 but also refuses 13% of real questions.

The token and cost figures are computed live in the notebook and the dashboard with the ALLaM tokenizer.

## Lab cells used

Eight cells from the course labs, adapted to the clinic and to ALLaM (`notebooks/mawid_project.ipynb`):

| # | Day | Lab code | Role in the project |
|---|---|---|---|
| 1 | 1 | Token comparison | Arabic vs English tokens, Qwen vs ALLaM |
| 2 | 1 | Request tokens + daily cost (+ RAG) | Monthly running cost |
| 3 | 2 | Schema (`PatientMessage`) | Structured extraction of booking requests |
| 4 | 2 | Valid rate & field accuracy | Reliability of the extraction |
| 5 | 3 | Arabic normalisation + chunk by section | The knowledge base |
| 6 | 3 | BM25 + search evaluation | Real search, real scores |
| 7 | 3 | Citation checker | Rejects answers that cite the wrong or an outdated page |
| 8 | 3 | Abstention threshold | Refuses questions the documents can't answer |

## Run the live demo (Google Colab)

1. Open `notebooks/run_demo_colab.ipynb` in Colab.
2. **Runtime → Change runtime type → T4 GPU.**
3. Run all cells. The first run downloads ALLaM (about 14 GB) and loads it in 4-bit (about 5 GB of GPU memory).
   This takes 5–10 minutes, so start it before you present.
4. Open the `https://….gradio.live` link it prints. The link works while the notebook is running, for up to 72 hours.

No GPU? Run `MAWID_NO_LLM=1 python app/app.py`. Search, safety rules, booking actions and the dashboard all work,
and answers are the top retrieved passage instead of generated text.

## Repository

```
mawid-clinic-assistant/
├── app/
│   ├── app.py            Gradio demo: chat + dashboard
│   ├── mawid_core.py     normalisation, BM25, evaluation, abstention, citations, safety rules, schema
│   └── llm.py            ALLaM tokenizer (with a SentencePiece fallback) and 4-bit model
├── data/
│   └── clinic_policies.md   9 pages, 27 sections, Arabic and English (invented)
├── notebooks/
│   ├── mawid_project.ipynb  the 8 lab cells
│   └── run_demo_colab.ipynb starts the live demo
└── requirements.txt
```

## Limitations

- The clinic, its prices and its policies are invented. Booking actions use sample appointments, not a real system.
- Retrieval is keyword-based (BM25). A multilingual embedding model plus hybrid search (Day 3, Lab 2, Code 3) is the
  next step for paraphrased questions.
- Cost figures use the course's example prices, not a real provider's.
- ALLaM-7B in 4-bit on a T4 takes several seconds per answer. Generated answers are checked for citations, not for
  every fact.

## Acknowledgements

Built on the labs of the SDAIA Academy course *هندسة تطبيقات النماذج اللغوية الكبيرة*, taught by أ. لطيفة سعد.
Model: [ALLaM-7B-Instruct-preview](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) (Apache-2.0).
