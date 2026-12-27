"""Run: python evaluate.py  -> retrieval and answer metrics, saved to eval_results.json"""
import json, sys, time
from dotenv import load_dotenv
load_dotenv()
import os
from app import rag

# question | expected document (0 = must abstain) | text the supporting chunk must contain
CASES = """What is the minimum fixed deposit amount?|1|1,000
What is the smallest amount to open an FD?|1|1,000
How much extra interest do senior citizens get?|1|0.50%
What is the maximum deposit per FD booking?|1|50,00,000
How long does UPI auto-reversal take?|2|T+2
What compensation applies if a UPI refund is delayed?|2|100
What does response code U69 mean?|2|timeout
My money was debited but the payment failed, when is it returned?|2|T+2
What cashback does the card give on retail transactions?|3|1.0%
What is the cashback on online e-commerce transactions?|3|2.0%
Is the savings account zero balance?|4|zero
Is there a penalty for not maintaining minimum average balance?|4|penalty
What is the foreclosure charge before 24 months?|5|3%~3.0%
What is the foreclosure charge after 24 months?|5|1.5%
What is the personal loan processing fee?|5|processing fee
Which documents are accepted for KYC?|6|Officially Valid
What is needed for Video KYC?|6|Video KYC
Does FinBase offer a 30-year home loan?|0|
What is the weather in Mumbai today?|0|
Can I buy Bitcoin through FinBase?|0|"""

def found(must, text):          # "a~b" accepts either wording
    return any(m.lower() in text.lower() for m in must.split("~"))

r = rag.Retriever(); rows = []; llm_on = bool(os.getenv("GEMINI_API_KEY"))
for line in CASES.splitlines():
    q, doc, must = line.split("|"); doc = int(doc)
    hits, relevant = r.search(q)
    ok = [h["source"] == f"sample_{doc}.pdf" and found(must, h["text"]) for h in hits]
    res = rag.answer(r, q)
    row = {"question": q, "answerable": doc > 0, "abstained": not res["grounded"], "answer": res["answer"],
           "rr": next((1 / (i + 1) for i, x in enumerate(ok) if x), 0), "precision": sum(ok) / 4,
           "cited": any(s["document"] == f"sample_{doc}.pdf" for s in res["sources"]),
           "has_value": found(must, res["answer"])}
    rows.append(row)
    if llm_on: time.sleep(8)       # stay under free-tier rate limits

a = [x for x in rows if x["answerable"]]; u = [x for x in rows if not x["answerable"]]
avg = lambda xs: round(sum(xs) / len(xs), 3)
summary = {"mode": rag.MODE, "llm": llm_on, "questions": len(rows),
           "hit@4": avg([x["rr"] > 0 for x in a]), "mrr": avg([x["rr"] for x in a]),
           "precision@4": avg([x["precision"] for x in a]),
           "citation_accuracy": avg([x["cited"] for x in a]),
           "answer_contains_value": avg([x["has_value"] for x in a]),
           "abstention_accuracy": avg([x["abstained"] for x in u])}
print(json.dumps(summary, indent=2))
(rag.ROOT / "eval_results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))
