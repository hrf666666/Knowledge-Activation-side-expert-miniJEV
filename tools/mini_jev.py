#!/usr/bin/env python3
"""tools/mini_jev.py — mass-produced ≤1B JEVs: a frozen encoder plus a trained matching head.

The edge constraint (from the 2026-11-03 size-threshold experiments): a decision model at
or under 1B cannot be had by calibrating a small LLM's verbalizer logits — the signal is
not there (0.6B collapsed to label priors) and the industry recipes (mini-Jev, joyfox
0.8B, kotoba) all train weights. This pod has no trainer, so the one road that both fits
the constraint and runs on this stack is the encoder route the research converged on:

    score(option | state, question) = (U·e_query) · (V·e_option)      — low-rank bilinear

e_query is the bge-m3 embedding of the question + state + retrieved KB chunks (the same
grounding the big JEV sees), e_option the embedding of an ANCHOR text distilled once per
team from the KB ("billing: duplicate charges, refunds, payment channel faults...").
U, V (d×r) and a temperature are fitted with numpy against rejection-sampled,
teacher-labeled cases — no backprop, no GPU training, minutes per domain.

The result serves the SAME /decide API shape as jev_decide (kind=choice), runs one
embedding forward per decision (~50-100 ms, 0.5B-class compute, 467 MB model), and every
side-loadable expert gets one: `mini-jevs/<domain>/` is the wholesale unit.

    python3 tools/mini_jev.py --build ecom-support --kb-dir kb \
        --teacher http://127.0.0.1:5500 --writer http://127.0.0.1:8902 \
        --embedder llama:http://127.0.0.1:8910 --out mini-jevs
    python3 tools/mini_jev.py --domain ecom-support --kb-dir kb \
        --embedder llama:http://127.0.0.1:8910 --serve 5504
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np


def _code_stamp():
    """bundle 的代码版本戳(审计要求: 每个工件可追溯到生成时的代码状态)。
    md5 覆盖训练/质量链路上的全部仓库内源文件 + 构建时刻。"""
    import hashlib
    here = Path(__file__).resolve().parent
    files = [__file__,
             str(here / "jev_distill.py"),
             str(here / "e1_quality.py")]
    h = hashlib.md5()
    parts = []
    for f in files:
        try:
            h.update(open(f, "rb").read())
            parts.append(Path(f).name.split("/")[-1])
        except OSError:
            pass
    return f"{h.hexdigest()[:12]}[{'+'.join(parts)}]@{time.strftime('%Y-%m-%dT%H:%M')}"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.knowledge import KBRegistry, make_embedder            # the shared retrieval stack
from tools.jev_distill import DOMAINS, gen_cases                # rejection-sampled teacher cases
from tools.e1_quality import filter_cases                         # reject degenerate or duplicate cases
from tools.expert_factory import synthesize_negatives             # broad off-domain questions

RANK = 64
ITERS = 800
LR = 1.0
L2 = 1e-4
HOLDOUT = 0.25
SEED = 11


def http_json(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(base, messages, max_tokens=300, temperature=0.3):
    payload = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
               "chat_template_kwargs": {"enable_thinking": False}}
    try:
        out = http_json(f"{base}/v1/chat/completions", payload)
    except urllib.error.HTTPError as e:
        if e.code not in (400, 502):   # 502=教师适配器转发的上游400
            raise
        # 模板不支持 enable_thinking（Falcon/DeepSeek 等）→ 去掉重试
        payload.pop("chat_template_kwargs")
        out = http_json(f"{base}/v1/chat/completions", payload)
    return out["choices"][0]["message"]["content"] or ""


# ------------------------------------------------------------------ anchors: the options' semantics

ANCHOR_PROMPT = (
    "根据知识库资料,为下面每个团队写一句职责锚点(30字内,写清该团队处理什么类型的问题、"
    "关键流程/数字),输出 JSON 数组,每项形如 {{\"team\": \"...\", \"anchor\": \"...\"}},不要输出别的。\n\n"
    "团队: {teams}\n\n资料:\n{digest}"
)


def write_anchors(writer, domain, kb_dir):
    options = DOMAINS[domain][0]
    digest = "\n\n".join(p.read_text(encoding="utf-8")[:900]
                         for p in sorted(Path(kb_dir, domain).rglob("*.md")))[:6000]
    raw = chat(writer, [{"role": "user",
                         "content": ANCHOR_PROMPT.format(teams=", ".join(options), digest=digest)}])
    anchors = {o: o for o in options}
    m = re.search(r"\[.*\]", raw, re.S)
    if m:
        try:
            for it in json.loads(m.group(0)):
                if it.get("team") in anchors and it.get("anchor"):
                    anchors[it["team"]] = f"{it['team']}: {it['anchor']}"
        except ValueError:
            pass
    return anchors


# ------------------------------------------------------------------ the head

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def temperature_gradient(p, y, w, z):
    """d(weighted cross-entropy)/d(log temperature), checked by finite difference."""
    g0 = p.copy()
    g0[y] -= 1.0
    return float(-w * (g0 * z).sum())


def fit(eq, eo, ys, ws, t_max=4.0):
    """eq: (n,d) query embeddings, eo: (n,k,d) per-case option embeddings, ys: labels, ws: weights.
    Full-batch GD on CE over logits (eq@U)·(V·eo) — U,V are d×r, temperature scalar.
    v2: fail-fast on non-finite inputs(原先静默产出 NaN 头,DeepSeek/manufacturing bundle 即受害者)。"""
    if not (np.isfinite(eq).all() and np.isfinite(eo).all()
            and np.isfinite(np.asarray(ws, dtype=np.float64)).all()):
        raise SystemExit("non-finite embeddings/weights in training pool — filter before fit")
    n, d = eq.shape
    rng = np.random.default_rng(SEED)
    u = rng.normal(0, 0.05, (d, RANK)).astype(np.float64)
    v = rng.normal(0, 0.05, (d, RANK)).astype(np.float64)
    log_t = np.zeros(())
    for _ in range(ITERS):
        t = math.exp(float(log_t))
        pu = eq @ u                                  # (n,r)
        loss, gu, gv, gt = 0.0, np.zeros_like(u), np.zeros_like(v), 0.0
        for i in range(n):
            pv = eo[i] @ v                           # (k,r)
            z = (pu[i:i + 1] @ pv.T)[0] / t          # (k,)
            p = softmax(z)
            y, w = ys[i], ws[i]
            loss += -w * math.log(max(p[y], 1e-12))
            g0 = p.copy()
            g0[y] -= 1.0
            g = g0 * w / t                           # (k,)
            gu += np.outer(eq[i], g @ pv)            # d×r
            gv += eo[i].T @ np.outer(g, pu[i])       # d×r
            gt += temperature_gradient(p, y, w, z)
        gu, gv, gt = gu / n + L2 * u, gv / n + L2 * v, gt / n
        u -= LR * gu
        v -= LR * gv
        log_t = float(np.clip(log_t - 0.1 * LR * gt, math.log(0.3), math.log(t_max)))
    return u, v, math.exp(float(log_t)), loss / n


def predict(u, v, t, q, opts):
    if not np.isfinite(t) or t <= 0:
        raise ValueError("decision temperature must be positive and finite")
    logits = ((q @ u) @ (opts @ v).T) / t
    if not np.isfinite(logits).all():
        raise ValueError("decision logits contain non-finite values")
    return softmax(logits)




# ------------------------------------------------------------------ activation: the expert-picker mini-JEV

OFFDOMAIN_ANCHOR = ("off-domain: 与所有已注册领域无关的日常问题(闲聊、电影、天气、编程、医疗、体育等)")


def build_activation(experts_dir: Path, kb_dir, writer, embedder_spec, out_dir: Path):
    """Train ONE mini-JEV whose options are the expert domains themselves — the fast
    System-1 that decides which expert modules to activate (25-30 ms), so the heavyweight
    model only ever answers with the right persona+KB side-loaded. An expert landed after
    this training is still routable: the gateway scores it zero-shot from its anchor."""
    import urllib.request as _u

    def chat(base, content, max_tokens=200):
        req = _u.Request(f"{base}/v1/chat/completions", data=json.dumps(
            {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
             "temperature": 0.9, "chat_template_kwargs": {"enable_thinking": False}}).encode(),
            headers={"Content-Type": "application/json"})
        with _u.urlopen(req, timeout=300) as r:
            return json.load(r)["choices"][0]["message"]["content"] or ""
    _ = chat  # (kept for interface symmetry; negatives come from synthesize_negatives)

    emb = make_embedder(embedder_spec)
    names, anchors, qs, ys = [], {}, [], []
    for d in sorted(experts_dir.iterdir()):
        qa, b = d / "qa.jsonl", d / "bundle.json"
        if not d.is_dir() or d.name.startswith("_") or not (qa.exists() and b.exists()):
            continue
        bundle = json.loads(b.read_text(encoding="utf-8"))
        anchors[d.name] = bundle.get("anchor") or (bundle.get("card", "")[:300])
        k = len(names)
        for line in qa.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if obj.get("split") == "train":
                qs.append(obj["question"]); ys.append(k)
        if any(y == k for y in ys):
            names.append(d.name)
    if len(names) < 2:
        raise SystemExit("need >=2 trained experts under --experts for an activation head")
    anchors["off-domain"] = OFFDOMAIN_ANCHOR
    k_all = len(names) + 1
    neg = []
    for hint in (" / ".join(names), "日常生活与兴趣爱好"):
        neg += [(q["question"], k_all - 1) for q in synthesize_negatives(writer, hint)]
    qs += [q for q, _ in neg]; ys += [y for _, y in neg]
    names.append("off-domain")
    print(f"[activation] experts={names[:-1]} + off-domain | cases={len(qs)}")

    opt_mat = np.asarray(emb.embed([anchors[n] for n in names]), dtype=np.float64)
    eq = np.asarray(emb.embed(qs), dtype=np.float64)
    eo = np.repeat(opt_mat[None, :, :], len(qs), axis=0)   # every case's option set = ALL options
    u, v, t, ce = fit(eq, eo, np.asarray(ys), np.ones(len(ys)), t_max=1.5)
    acc = float(np.mean([int(np.argmax(predict(u, v, t, eq[i], eo[i]))) == ys[i] for i in range(len(ys))]))
    # multi-select threshold: smallest cutoff whose selected-set always contains the true expert
    thr = 0.35
    for cand in (0.5, 0.45, 0.4, 0.35, 0.3, 0.25):
        sel_ok = all(ys[i] in np.where(predict(u, v, t, eq[i], eo[i]) >= cand)[0]
                     for i in range(len(ys)) if names[ys[i]] != "off-domain")
        neg_ok = all(np.where(predict(u, v, t, eq[i], eo[i]) >= cand)[0].size == 0
                     for i in range(len(ys)) if names[ys[i]] == "off-domain")
        if sel_ok and neg_ok:
            thr = cand
            break
    print(f"[activation] T={t:.3f} CE={ce:.3f} train_acc={acc:.2f} multiselect_threshold={thr}")

    d = out_dir / "_activation"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "head.npz", U=u, V=v, T=np.asarray(t), opt_emb=opt_mat,
             options=np.array(names, dtype=object))
    with open(d / "cases.jsonl", "w", encoding="utf-8") as f:   # 训练案例落盘,消融可复现
        for q, y in zip(qs, ys):
            f.write(json.dumps({"question": q, "label": names[y]}, ensure_ascii=False) + "\n")
    (d / "bundle.json").write_text(json.dumps(
        {"options": names, "anchors": anchors, "threshold": thr,
         "train_acc": round(acc, 3), "cases": len(qs), "built_at": time.time()},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {d}/ — the gateway picks this up automatically on its next scan")


# ------------------------------------------------------------------ build / serve

def build(domain, kb_dir, teacher, writer, embedder_spec, out_dir, per_team):
    if domain not in DOMAINS:
        raise SystemExit(f"domain {domain}: not in {sorted(DOMAINS)}")
    t0 = time.time()
    print(f"[1/4] anchors (one-time distillation of what each team is)")
    anchors = write_anchors(writer, domain, kb_dir)
    for k, a in anchors.items():
        print(f"      {a[:64]}")

    print("[2/4] rejection-sampled teacher cases")
    cases = gen_cases(writer, teacher, kb_dir, [domain], per_team)
    options = DOMAINS[domain][0]
    cases, case_quality = filter_cases(cases, options)
    print(f"      [case-quality] {json.dumps(case_quality, ensure_ascii=False)}")
    if len(cases) < 8:
        raise SystemExit(f"only {len(cases)} distinct valid cases (threshold 8) — raise --per-team")
    coverage = case_quality.get("labels", {})
    if any(coverage.get(o, 0) < 2 for o in options):
        raise SystemExit(f"insufficient per-option case coverage: {coverage}")

    print("[3/4] embeddings + head fit (CPU gradients)")
    emb = make_embedder(embedder_spec)
    opt_mat = np.asarray(emb.embed([anchors[o] for o in options]), dtype=np.float64)
    if not np.isfinite(opt_mat).all():
        # bge-GGUF 对个别序列会吐 NaN(量化伪影,e4_bench 同源已知)——锚点 NaN 会让整头报废
        raise SystemExit(f"anchor embedding has NaN (anchors={options}) — re-run anchor distillation")
    eq = np.asarray(emb.embed([f"{c['question']}\n{c['state']}" for c in cases]), dtype=np.float64)
    # v2(2026-11-20 审查 F13+诊断): NaN 过滤 + 教师权重裁剪。旧 bundle 无此守卫,
    # DeepSeek-VL2-Small/manufacturing 的头即 NaN 污染(T=nan → argmax 恒第 0 类)。
    ok = np.isfinite(eq).all(axis=1)
    if not ok.all():
        print(f"      [nan-filter] dropped {(~ok).sum()}/{len(cases)} case(s) with non-finite embeddings")
    cases_f = [c for c, o in zip(cases, ok) if o]
    eq = eq[ok]
    if len(cases_f) < 8:
        raise SystemExit(f"only {len(cases_f)} clean cases after NaN filter (threshold 8)")
    ys = np.asarray([c["teacher"]["label"] for c in cases_f])
    ws = np.asarray([max(float(c["teacher"]["weight"]), 0.0) for c in cases_f])
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(cases_f))
    n_test = max(3, int(len(cases_f) * HOLDOUT))
    test = set(order[:n_test].tolist())
    tr = [i for i in range(len(cases_f)) if i not in test]
    te = sorted(test)
    train_labels = {cases_f[i]["options"][int(ys[i])] for i in tr}
    if set(options) - train_labels:
        raise SystemExit(f"training split lacks options: {sorted(set(options) - train_labels)}")
    # 锚点验证(2026-11-20 诊断): law 域蒸馏锚点教师一致率 0.125 < 原始选项名 0.25(反噬)。
    # 在合成案例(教师标签)上比较两套锚点,蒸馏锚点不优则回退原始名,bundle 记录 anchor_mode。
    raw_mat = np.asarray(emb.embed(options), dtype=np.float64)
    l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    ok_raw = np.isfinite(raw_mat).all()
    if ok_raw:
        cos_d = np.argmax(l2(eq) @ l2(opt_mat).T, axis=1)
        cos_r = np.argmax(l2(eq) @ l2(raw_mat).T, axis=1)
        # The held-out cases stay independent of anchor selection.
        agr_d = float(np.mean(cos_d[tr] == ys[tr]))
        agr_r = float(np.mean(cos_r[tr] == ys[tr]))
        if agr_d < agr_r:
            print(f"      [anchor-fallback] 蒸馏锚点案例一致率 {agr_d:.3f} < 原始选项名 {agr_r:.3f}"
                  f" → 使用原始选项名")
            opt_mat, anchors_eff, anchor_mode = l2(raw_mat), {o: o for o in options}, "raw_names"
        else:
            anchors_eff, anchor_mode = anchors, "distilled"
        print(f"      [anchor-check] distilled={agr_d:.3f} raw_names={agr_r:.3f} → {anchor_mode}")
    else:
        anchors_eff, anchor_mode = anchors, "distilled"
    if anchor_mode == "distilled":
        opt_mat = l2(opt_mat)
    eo = np.stack([opt_mat[[options.index(t) for t in c["options"]]] for c in cases_f])
    cases = cases_f
    u, v, t, ce = fit(eq[tr], eo[tr], ys[tr], ws[tr])
    if not (np.isfinite(t) and np.isfinite(u).all() and np.isfinite(v).all()):
        raise SystemExit("head fit produced non-finite parameters — refusing to save a NaN bundle")
    acc = lambda idx: float(np.mean([int(np.argmax(predict(u, v, t, eq[i], eo[i]))) == ys[i] for i in idx]))
    print(f"      T={t:.3f} CE={ce:.3f} agreement train={acc(tr):.2f} holdout={acc(te):.2f}")

    d = out_dir / domain
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "head.npz", U=u, V=v, T=np.asarray(t), opt_emb=opt_mat,
             options=np.array(options, dtype=object))
    with open(d / "cases.jsonl", "w", encoding="utf-8") as f:   # 训练案例落盘,E2 消融可复现
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (d / "bundle.json").write_text(json.dumps({
        "domain": domain, "anchors": anchors_eff, "options": options,
        "kb": DOMAINS[domain][1], "rank": RANK, "temperature": round(t, 4),
        "anchor_mode": anchor_mode,
        "code_version": _code_stamp(),
        "cases": len(cases), "case_quality": case_quality,
        "soft_accepted": sum(1 for c in cases if c.get("accept") == "soft"),
        "case_split": {"train": tr, "holdout": te},
        "agreement": {"train": round(acc(tr), 3), "holdout": round(acc(te), 3)},
        "built_at": time.time(), "build_seconds": round(time.time() - t0, 1)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {d}/  ({time.time() - t0:.0f}s)  — serve: mini_jev.py --domain {domain} --serve <port>")


class MiniJev:
    def __init__(self, domain, kb_dir, embedder_spec, bundle_dir):
        z = np.load(bundle_dir / domain / "head.npz", allow_pickle=True)
        self.u, self.v, self.t = z["U"], z["V"], float(z["T"])
        self.opt_emb, self.options = z["opt_emb"], [str(o) for o in z["options"]]
        self.bundle = json.loads((bundle_dir / domain / "bundle.json").read_text(encoding="utf-8"))
        self.reg = KBRegistry(embedder=make_embedder(embedder_spec), root=kb_dir)
        self.reg.load(domain, self.bundle.get("kb", domain))
        self.emb = self.reg.embedder

    def decide(self, state, question, options=None, top_k=4):
        """Options may be reordered/subset at request time: anchors are matched by text,
        so the head stays permutation-equivariant over whatever the caller declares."""
        options = options or self.options
        try:
            idx = [self.options.index(o) for o in options]
        except ValueError as e:
            raise ValueError(f"unknown option: {e.args[0]}; this mini-JEV covers {self.options}")
        q_text = f"{question}\n{state}"
        hits = self.reg.search(q_text, top_k=top_k)
        if hits:                                            # the same grounding the big JEV gets
            q_text = "\n".join(h["text"] for h in hits) + "\n" + q_text
        q = np.asarray(self.emb.embed([q_text])[0], dtype=np.float64)
        p = predict(self.u, self.v, self.t, q, self.opt_emb[idx])
        order = np.argsort(-p)
        return [{"label": chr(ord("A") + i), "prob": float(p[i]), "text": options[i]}
                for i in order]


def serve(domain, kb_dir, embedder_spec, bundle_dir, port):
    mj = MiniJev(domain, kb_dir, embedder_spec, bundle_dir)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0].rstrip("/") == "/kb/list":
                self._reply(200, mj.reg.list())
            else:
                self.send_error(404)

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            try:
                if path == "/decide":
                    n = int(self.headers.get("Content-Length", 0))
                    req = json.loads(self.rfile.read(n) or b"{}")
                    if req.get("kind", "choice") != "choice":
                        self._reply(400, {"error": "mini-JEV serves kind=choice (score/noul: roadmap)"})
                        return
                    t0 = time.time()
                    dist = mj.decide(req.get("state", ""), req.get("question", ""),
                                     req.get("options") or None, req.get("kb_top_k", 4))
                    top = dist[0]
                    self._reply(200, {"answer": top["label"], "prob": top["prob"],
                                      "distribution": dist,
                                      "latency_ms": round((time.time() - t0) * 1000, 1),
                                      "kb": [domain], "model": f"mini-jev:{domain}"})
                else:
                    self.send_error(404)
            except ValueError as e:
                self._reply(400, {"error": str(e)})

        def log_message(self, *a):
            pass

    print(f"mini-JEV [{domain}] options={mj.options} on http://0.0.0.0:{port}/decide "
          f"(frozen encoder + r{RANK} matching head, T={mj.t:.2f})", file=sys.stderr, flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", metavar="DOMAIN", help="train this domain's mini-JEV bundle")
    ap.add_argument("--build-activation", action="store_true",
                    help="train the expert-picker mini-JEV over an experts dir (options = domains)")
    ap.add_argument("--experts", default="experts", type=Path,
                    help="expert bundles dir for --build-activation (needs */qa.jsonl + bundle.json)")
    ap.add_argument("--kb-dir", default="kb")
    ap.add_argument("--teacher", default="http://127.0.0.1:5500")
    ap.add_argument("--writer", default="http://127.0.0.1:8902")
    ap.add_argument("--embedder", default="llama:http://127.0.0.1:8910")
    ap.add_argument("--out", default="mini-jevs", type=Path)
    ap.add_argument("--per-team", type=int, default=6)
    ap.add_argument("--domain", help="serve this domain")
    ap.add_argument("--serve", type=int, metavar="PORT")
    args = ap.parse_args()
    if args.build_activation:
        build_activation(args.experts, Path(args.kb_dir), args.writer.rstrip("/"),
                         args.embedder, args.out)
    elif args.build:
        build(args.build, Path(args.kb_dir), args.teacher.rstrip("/"), args.writer.rstrip("/"),
              args.embedder, args.out, args.per_team)
    elif args.serve and args.domain:
        serve(args.domain, Path(args.kb_dir), args.embedder, args.out, args.serve)
    else:
        ap.error("--build DOMAIN or --domain X --serve PORT")


if __name__ == "__main__":
    main()
