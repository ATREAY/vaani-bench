"""Token Factory contract probes: check the claims in GET /v2/models against real behaviour.

Each probe is cheap (short prompts, few tokens). It tests what the model list advertises:
seed reproducibility, reasoning on/off, decision-model limits (Prism vs Clef), embedding
normalisation and prefixes, the /v2/responses endpoint, and access errors for beta models.

Run:  uv run python -m vaanibench.tokenfactory
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

import httpx

from .config import get_settings

BASE = "https://api.sarvam.ai"


class TF:
    def __init__(self) -> None:
        s = get_settings()
        self.h = {"api-subscription-key": s.api_key, "Content-Type": "application/json"}
        self.log: list[dict] = []

    def post(self, path: str, body: dict, label: str) -> tuple[int, dict | str, float]:
        t = time.perf_counter()
        for attempt in range(4):
            try:
                r = httpx.post(BASE + path, headers=self.h, json=body, timeout=120)
            except Exception as e:  # network
                if attempt < 3:
                    time.sleep(2 ** attempt); continue
                return 0, f"{type(e).__name__}: {e}", time.perf_counter() - t
            if r.status_code == 429 and attempt < 3:
                time.sleep(float(r.headers.get("retry-after", 2 ** attempt))); continue
            break
        dt = time.perf_counter() - t
        try:
            j = r.json()
        except Exception:
            j = r.text[:300]
        self.log.append({"label": label, "path": path, "status": r.status_code, "secs": round(dt, 2),
                         "request_id": r.headers.get("x-request-id"),
                         "body": {k: v for k, v in body.items() if k != "input"} if isinstance(body, dict) else None,
                         "response": j if not isinstance(j, dict) else _trim(j)})
        return r.status_code, j, dt

    def get(self, path: str) -> dict:
        return httpx.get(BASE + path, headers=self.h, timeout=60).json()


def _trim(j: dict) -> dict:
    s = json.dumps(j, ensure_ascii=False)
    return j if len(s) < 3000 else {"_truncated": s[:3000]}


def content(j) -> str:
    try:
        return j["choices"][0]["message"]["content"] or ""
    except Exception:
        return ""


PROMPT = [{"role": "user", "content": "Write one short, unusual sentence about a monsoon in Mumbai."}]


def probe_seed(tf: TF, models: dict, out: list) -> None:
    """Advertised seed_reproducible vs reality: 3 calls with the same seed, 3 without."""
    for mid in ["sarvam-105b", "sarvam-105b-conversations", "gemma4"]:
        m = models.get(mid, {})
        extra = {"reasoning_effort": "none"} if (m.get("reasoning") or {}).get("can_disable") else {}
        seeded = [content(tf.post("/v2/chat/completions", {"model": mid, "messages": PROMPT, "temperature": 1.0,
                                                           "seed": 42, "max_tokens": 60, **extra}, f"seed {mid}")[1])
                  for _ in range(3)]
        free = [content(tf.post("/v2/chat/completions", {"model": mid, "messages": PROMPT, "temperature": 1.0,
                                                         "max_tokens": 60, **extra}, f"noseed {mid}")[1])
                for _ in range(2)]
        same = len(set(seeded)) == 1 and seeded[0] != ""
        claim = m.get("seed_reproducible")
        out.append({"probe": "seed", "model": mid, "advertised_seed_reproducible": claim,
                    "seeded_identical": same, "distinct_seeded": len(set(seeded)),
                    "unseeded_distinct": len(set(free)), "samples": seeded[:2],
                    "deviation": (claim is True and not same) or (claim is False and same and len(set(free)) > 1)})


def probe_reasoning(tf: TF, models: dict, out: list) -> None:
    """reasoning.can_disable claims: 'none' must work where advertised and be rejected where not."""
    for mid in ["sarvam-105b", "glm5.3-flash", "deepseekv4.1-flash-1214", "qwen38-27b", "gemma4"]:
        m = models.get(mid, {})
        r = m.get("reasoning")
        st, j, dt = tf.post("/v2/chat/completions", {"model": mid, "reasoning_effort": "none", "max_tokens": 20,
                                                     "messages": [{"role": "user", "content": "Say OK."}]},
                            f"reasoning none {mid}")
        expect_ok = bool(r and r.get("can_disable")) or r is None
        out.append({"probe": "reasoning_effort=none", "model": mid, "advertised": r and {k: r.get(k) for k in ("can_disable", "efforts")},
                    "status": st, "secs": round(dt, 2), "error": None if st == 200 else str(j)[:200],
                    "deviation": (st == 200) != expect_ok})
        # an effort that is NOT advertised
        bad = "medium" if r and "medium" not in (r.get("efforts") or []) else None
        if bad:
            st2, j2, _ = tf.post("/v2/chat/completions", {"model": mid, "reasoning_effort": bad, "max_tokens": 20,
                                                          "messages": [{"role": "user", "content": "Say OK."}]},
                                 f"reasoning {bad} {mid}")
            out.append({"probe": f"reasoning_effort={bad} (not advertised)", "model": mid, "status": st2,
                        "error": None if st2 == 200 else str(j2)[:200], "deviation": st2 == 200})


def probe_decision(tf: TF, models: dict, out: list) -> None:
    """Prism vs Clef: advertised choice/score limits and probability sanity."""
    state = {"review": "The delivery was late but the food was excellent."}
    for mid in ["sarvam-prism", "clef"]:
        d = models.get(mid, {}).get("decision", {})
        cmin = d.get("choice_options", {}).get("min")
        smin = d.get("score_levels", {}).get("min")
        # 1-option choice: allowed only if min == 1
        st, j, _ = tf.post("/v2/systemone", {"model": mid, "state": state, "questions": {
            "q": {"type": "choice", "instructions": "Overall sentiment?", "options": ["mixed"]}}}, f"choice1 {mid}")
        out.append({"probe": "choice with 1 option", "model": mid, "advertised_min": cmin, "status": st,
                    "response": str(j)[:220], "deviation": (st == 200) != (cmin == 1)})
        # 3-option choice: probabilities should sum to ~1
        st, j, _ = tf.post("/v2/systemone", {"model": mid, "state": state, "questions": {
            "q": {"type": "choice", "instructions": "Overall sentiment?", "options": ["positive", "negative", "mixed"]}}},
            f"choice3 {mid}")
        probs = None
        try:
            a = j["answers"]["q"]
            probs = a.get("choice") or a.get("probabilities") or a
        except Exception:
            pass
        total = None
        if isinstance(probs, dict):
            vals = [v for v in probs.values() if isinstance(v, (int, float))]
            total = round(sum(vals), 3) if vals else None
        elif isinstance(probs, list) and all(isinstance(v, (int, float)) for v in probs):
            total = round(sum(probs), 3)
        out.append({"probe": "choice with 3 options", "model": mid, "status": st, "answer": str(probs)[:220],
                    "sum": total, "deviation": st != 200 or (total is not None and abs(total - 1) > 0.02)})
        # score with 1 level / below advertised min
        st, j, _ = tf.post("/v2/systemone", {"model": mid, "state": state, "questions": {
            "q": {"type": "score", "instructions": "How positive is it?", "levels": 1, "criteria": ["positive"]}}},
            f"score1 {mid}")
        out.append({"probe": "score with 1 level", "model": mid, "advertised_min": smin, "status": st,
                    "response": str(j)[:220], "deviation": (st == 200) != (smin == 1)})
        # noul in Hindi vs English (same question): calibration consistency
        ps = {}
        for lang, instr in [("en", "Is the customer happy with the food?"),
                            ("hi", "क्या ग्राहक खाने से खुश है?")]:
            st, j, _ = tf.post("/v2/systemone", {"model": mid, "state": state, "questions": {
                "q": {"type": "noul", "instructions": instr, "criteria": {"true": "yes", "false": "no"}}}},
                f"noul-{lang} {mid}")
            try:
                ps[lang] = j["answers"]["q"]["noul"]
            except Exception:
                ps[lang] = f"HTTP {st}: {str(j)[:120]}"
        gap = abs(ps["en"] - ps["hi"]) if all(isinstance(v, (int, float)) for v in ps.values()) else None
        out.append({"probe": "same noul question in English vs Hindi", "model": mid, "p": ps,
                    "gap": None if gap is None else round(gap, 3), "deviation": gap is not None and gap > 0.25})


def probe_embeddings(tf: TF, models: dict, out: list) -> None:
    m = models.get("embeddinggemma-2", {}).get("embedding", {})
    pre = (m.get("task_prefixes") or {})
    q = pre.get("query", "task: search result | query: ")
    texts = {"with_prefix": q + "train ticket refund", "no_prefix": "train ticket refund",
             "hindi": q + "ट्रेन टिकट रिफंड"}
    vecs = {}
    for k, t in texts.items():
        st, j, _ = tf.post("/v2/embeddings", {"model": "embeddinggemma-2", "input": t}, f"embed {k}")
        try:
            v = j["data"][0]["embedding"]
            vecs[k] = v
            n = math.sqrt(sum(x * x for x in v))
            out.append({"probe": f"embedding {k}", "status": st, "dims": len(v), "norm": round(n, 4),
                        "advertised_dims": m.get("dimensions"), "advertised_normalized": m.get("normalized"),
                        "deviation": len(v) != m.get("dimensions") or (m.get("normalized") and abs(n - 1) > 0.01)})
        except Exception:
            out.append({"probe": f"embedding {k}", "status": st, "response": str(j)[:220],
                        "deviation": k == "with_prefix"})
    if "with_prefix" in vecs and "hindi" in vecs:
        dot = sum(a * b for a, b in zip(vecs["with_prefix"], vecs["hindi"]))
        out.append({"probe": "embedding en vs hi same meaning (dot)", "dot": round(dot, 3), "deviation": False})
    st, j, _ = tf.post("/v2/embeddings", {"model": "embeddinggemma-2", "input": "x", "dimensions": 256},
                       "embed custom dims")
    out.append({"probe": "embedding dimensions=256 (advertised custom_dimensions=false)", "status": st,
                "response": str(j)[:200], "deviation": st == 200 and len((j.get("data") or [{}])[0].get("embedding", [])) == 256
                and m.get("custom_dimensions") is False})


def probe_misc(tf: TF, models: dict, out: list) -> None:
    # /v2/responses endpoint advertised for chat models
    st, j, dt = tf.post("/v2/responses", {"model": "sarvam-105b", "input": "Say OK.", "reasoning": {"effort": "none"},
                                           "max_output_tokens": 20}, "responses 105b")
    out.append({"probe": "/v2/responses sarvam-105b", "status": st, "secs": round(dt, 2), "response": str(j)[:260],
                "deviation": st != 200})
    # beta models not provisioned: is the error clear?
    for mid in ["deepseekv4-pro", "kimi-k3.1-pro"]:
        st, j, _ = tf.post("/v2/chat/completions", {"model": mid, "max_tokens": 10,
                                                    "messages": [{"role": "user", "content": "Say OK."}]}, f"beta {mid}")
        out.append({"probe": "beta model without provisioning", "model": mid, "status": st, "response": str(j)[:260],
                    "deviation": st == 200})
    # max_tokens above advertised default/limit for 105b-conversations (context 32k, default max 2048)
    st, j, _ = tf.post("/v2/chat/completions", {"model": "sarvam-105b-conversations", "max_tokens": 40000,
                                                "messages": [{"role": "user", "content": "Say OK."}]},
                       "max_tokens over context 105b-conv")
    out.append({"probe": "max_tokens 40000 > context 32000 (105b-conversations)", "status": st,
                "response": str(j)[:220], "deviation": False})


def main() -> None:
    tf = TF()
    models = {m["id"]: m for m in tf.get("/v2/models").get("data", [])}
    out: list[dict] = []
    for fn in (probe_seed, probe_reasoning, probe_decision, probe_embeddings, probe_misc):
        try:
            fn(tf, models, out)
        except Exception as e:
            out.append({"probe": fn.__name__, "crash": f"{type(e).__name__}: {e}", "deviation": None})
        print(f"done {fn.__name__}", flush=True)
    d = Path("results") / f"{datetime.now():%Y%m%d-%H%M%S}-tokenfactory"
    d.mkdir(parents=True, exist_ok=True)
    (d / "probes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    (d / "calls.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in tf.log))
    lines = ["# Token Factory contract probes", "", "| Probe | Model | Deviation | Detail |", "|---|---|---|---|"]
    for o in out:
        det = {k: v for k, v in o.items() if k not in ("probe", "model", "deviation")}
        lines.append(f"| {o.get('probe')} | {o.get('model', '')} | {'**YES**' if o.get('deviation') else 'no'} | "
                     f"{json.dumps(det, ensure_ascii=False)[:300].replace('|', '/')} |")
    (d / "report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {d}/report.md")


if __name__ == "__main__":
    main()
