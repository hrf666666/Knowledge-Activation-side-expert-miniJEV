#!/usr/bin/env python3
"""tools/multimodal_jev.py — 多模态小 JEV:工单图片 + 文字 → 团队路由。

Architecture:
  e_query = concat( clip_image(path)[:512], bge_text(state)[:1024] )  → 1536-dim
  e_option = bge_text(anchor)                                          → 1024-dim
  logit_i = (U·e_query) · (V·e_option)  where U: 1536×r, V: 1024×r

与 mini_jev.py 同一套 /decide API 形态,但查询侧多了一半视觉嵌入;匹配头天然处理
非对称维度,U 投影融合查询、V 投影纯文本锚点,秩 r 隐空间点积给分——编码器自身
不需要跨模态对齐,头学它。数据集是静态文件(mm_build_dataset.py 生成,种子化渲染,
评测图训练时从未见过),训练后落盘 head.npz + bundle.json,不再像 PoC 那样进程退出
即丢。

    python3 tools/multimodal_jev.py --build ecom-support \
        --data mm-data --embedder llama:http://127.0.0.1:8910 \
        --clip models/chinese-clip --out mini-jevs
    python3 tools/multimodal_jev.py --eval ecom-support --data ../mm-data --out mini-jevs
    python3 tools/multimodal_jev.py --domain ecom-support --data ../mm-data --serve 5505

输入图片支持本地路径 / http(s) URL / data URL(base64)。坑(已修,沿用):嵌入必须
L2 归一化再训,否则 matmul 溢出 → p=nan。
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.knowledge import KBRegistry, make_embedder

RANK = 32
ITERS = 500
LR = 0.15
SEED = 11
HOLDOUT = 0.25
CLIP_DIR_DEFAULT = "models/chinese-clip"   # repo-relative; override with --clip / $CLIP_DIR


# ------------------------------------------------------------------ encoders

def get_encoders(clip_dir=CLIP_DIR_DEFAULT, embedder_spec="llama:http://127.0.0.1:8910"):
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor
    clip_model = ChineseCLIPModel.from_pretrained(clip_dir, torch_dtype=torch.float32)
    clip_proc = ChineseCLIPProcessor.from_pretrained(clip_dir)
    clip_model.eval()
    return clip_model, clip_proc, make_embedder(embedder_spec)


def embed_images(clip_model, clip_proc, pil_images):
    """一批 PIL 图 → 512-d 视觉嵌入(vision_model + visual_projection)。"""
    import torch
    inputs = clip_proc(images=list(pil_images), return_tensors="pt")
    with torch.no_grad():
        out = clip_model.vision_model(pixel_values=inputs["pixel_values"])
        pooled = clip_model.visual_projection(out.pooler_output)
    return pooled.numpy().astype(np.float64)


def embed_image(clip_model, clip_proc, img_path):
    img = Image.open(img_path).convert("RGB")
    return embed_images(clip_model, clip_proc, [img])[0]


def read_image_ref(ref: str) -> Image.Image:
    """图片引用:本地路径 / http(s) URL / data URL。"""
    if ref.startswith("data:"):
        raw = base64.b64decode(ref.split(",", 1)[1])
    elif ref.startswith(("http://", "https://")):
        with urllib.request.urlopen(ref, timeout=30) as r:
            raw = r.read()
    else:
        raw = Path(ref).read_bytes()
    return Image.open(io.BytesIO(raw)).convert("RGB")


def make_scenario_images(out_dir="/tmp"):
    """向后兼容 PoC 的 4 张固定种子图(mm_*.png),供旧脚本/演示引用。"""
    from tools.mm_ticket_images import SLUG, render_ticket
    imgs = {}
    for kind, slug in SLUG.items():
        p = Path(out_dir) / f"mm_{slug}.png"
        render_ticket(kind, 0).save(p)
        imgs[kind] = str(p)
    return imgs


# ------------------------------------------------------------------ the head (asymmetric dims: query=1536, option=1024)

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def temperature_gradient(p, y, w, z):
    """d(weighted cross-entropy)/d(log temperature), checked by finite difference."""
    g0 = p.copy()
    g0[y] -= 1.0
    return float(-w * (g0 * z).sum())


def fit_head(eqs, eos, ys, ws, q_dim, o_dim, rank=RANK):
    if not (np.isfinite(eqs).all() and np.isfinite(eos).all()
            and np.isfinite(np.asarray(ws, dtype=np.float64)).all()):
        raise SystemExit("non-finite training inputs")
    rng = np.random.default_rng(SEED)
    u = rng.normal(0, 0.05, (q_dim, rank))
    v = rng.normal(0, 0.05, (o_dim, rank))
    log_t = np.zeros(())
    n = len(eqs)
    for _ in range(ITERS):
        t = math.exp(float(log_t))
        loss, gu, gv, gt = 0.0, np.zeros_like(u), np.zeros_like(v), 0.0
        for i in range(n):
            pu = eqs[i] @ u  # (r,)
            pv = eos[i] @ v  # (k, r)
            z = (pu @ pv.T) / t
            p = softmax(z)
            y, w = ys[i], ws[i]
            loss += -w * math.log(max(p[y], 1e-12))
            g0 = p.copy(); g0[y] -= 1.0
            g = g0 * w / t
            gu += np.outer(eqs[i], g @ pv)
            gv += eos[i].T @ np.outer(g, pu)
            gt += temperature_gradient(p, y, w, z)
        gu, gv, gt = gu / n + 1e-4 * u, gv / n + 1e-4 * v, gt / n
        u -= LR * gu; v -= LR * gv
        log_t = float(np.clip(log_t - 0.1 * LR * gt, math.log(0.3), math.log(4.0)))
    return u, v, math.exp(float(log_t)), loss / n


def predict(u, v, t, q, opts):
    if not np.isfinite(t) or t <= 0:
        raise ValueError("decision temperature must be positive and finite")
    logits = ((q @ u) @ (opts @ v).T) / t
    if not np.isfinite(logits).all():
        raise ValueError("decision logits contain non-finite values")
    return softmax(logits)


def l2n(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-9)


# ------------------------------------------------------------------ dataset

def load_cases(data_dir: Path, split):
    with open(data_dir / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fuse_queries(cases, data_dir, clip_model, clip_proc, bge):
    """每张去重的图片只过一次 CLIP;文本批量过 bge;拼 1536-d 后整体 L2 归一化。"""
    uniq = sorted({str(data_dir / c["image"]) for c in cases})
    cache = {p: e for p, e in zip(uniq, embed_images(
        clip_model, clip_proc, [Image.open(p).convert("RGB") for p in uniq]))}
    texts = bge.embed([c["text"] for c in cases])
    qs = []
    for c, te in zip(cases, texts):
        fused = np.concatenate([cache[str(data_dir / c["image"])],
                                np.asarray(te, dtype=np.float64)])
        qs.append(fused)
    return l2n(np.stack(qs))


# ------------------------------------------------------------------ build / eval

def bundle_dir_for(out_dir: Path, domain: str) -> Path:
    return out_dir / f"{domain}-mm"


def build(domain, data_root, clip_dir, embedder_spec, out_dir):
    data_dir = data_root / domain
    anchors = json.loads((data_dir / "anchors.json").read_text(encoding="utf-8"))
    options = sorted(anchors)
    cases = load_cases(data_dir, "train")
    t0 = time.time()
    clip_model, clip_proc, bge = get_encoders(clip_dir, embedder_spec)

    print(f"[1/3] 嵌入 {len(cases)} 例(图片 {len({c['image'] for c in cases})} 张去重 + 文本 {len(cases)} 条)")
    eq = fuse_queries(cases, data_dir, clip_model, clip_proc, bge)
    opt_mat = l2n(np.asarray(bge.embed([anchors[o] for o in options]), dtype=np.float64))

    print("[2/3] 拟合匹配头(numpy 全批 GD)")
    ok = ~np.isnan(eq).any(axis=1)
    if not ok.all():
        print(f"      [NaN filter] dropped {int((~ok).sum())} rows")
        eq, cases = eq[ok], [c for c, k in zip(cases, ok) if k]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(cases))
    n_test = max(3, int(len(cases) * HOLDOUT))
    te = sorted(order[:n_test].tolist())
    tr = [i for i in range(len(cases)) if i not in te]
    eos = np.stack([opt_mat] * len(tr))
    ys_all = np.asarray([options.index(c["label"]) for c in cases])
    u, v, t, ce = fit_head(eq[tr], eos, ys_all[tr], np.ones(len(tr)), eq.shape[1], opt_mat.shape[1])

    def agreement(idx):
        return float(np.mean([int(np.argmax(predict(u, v, t, eq[i], opt_mat))) == ys_all[i]
                              for i in idx]))
    print(f"      T={t:.3f} CE={ce:.3f} agreement train={agreement(tr):.2f} holdout={agreement(te):.2f}")

    d = bundle_dir_for(out_dir, domain)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "head.npz", U=u, V=v, T=np.asarray(t), opt_emb=opt_mat,
             options=np.array(options, dtype=object))
    (d / "bundle.json").write_text(json.dumps({
        "domain": domain, "anchors": anchors, "options": options,
        "rank": RANK, "temperature": round(t, 4), "holdout": HOLDOUT,
        "cases": len(cases), "agreement": {"train": round(agreement(tr), 3),
                                           "holdout": round(agreement(te), 3)},
        "clip_dir": clip_dir, "query_dim": int(eq.shape[1]),
        "built_at": time.time(), "build_seconds": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/3] {d}/ — eval: multimodal_jev.py --eval {domain} --data ... --out {out_dir}")


def evaluate(domain, data_root, out_dir, clip_dir, embedder_spec):
    data_dir = data_root / domain
    d = bundle_dir_for(out_dir, domain)
    z = np.load(d / "head.npz", allow_pickle=True)
    u, v, t, opt_emb = z["U"], z["V"], float(z["T"]), z["opt_emb"]
    options = [str(o) for o in z["options"]]
    clip_model, clip_proc, bge = get_encoders(clip_dir, embedder_spec)

    cases = load_cases(data_dir, "eval")
    eq = fuse_queries(cases, data_dir, clip_model, clip_proc, bge)
    want = [options.index(c["label"]) for c in cases]
    got = [int(np.argmax(predict(u, v, t, eq[i], opt_emb))) for i in range(len(cases))]
    probs = [float(predict(u, v, t, eq[i], opt_emb).max()) for i in range(len(cases))]

    n = len(options)
    conf = [[0] * n for _ in range(n)]
    hits = 0
    for w, g in zip(want, got):
        conf[w][g] += 1
        hits += w == g
    print(f"eval: {hits}/{len(cases)}  (held-out 渲染图, 训练未见)")
    print("true/pred" + "".join(f"{o[:12]:>14s}" for o in options))
    for i, row in enumerate(conf):
        print(f"{options[i][:18]:>18s}" + "".join(f"{c:>14d}" for c in row))
    for i, o in enumerate(options):
        k = sum(conf[i])
        print(f"  {o:<18s} {conf[i][i]}/{k}")
    print(f"  max_prob: mean={np.mean(probs):.3f} min={np.min(probs):.3f}")

    neg_file = data_dir / "negatives.jsonl"
    if neg_file.exists():
        negs = load_cases(data_dir, "negatives")
        eqn = fuse_queries(negs, data_dir, clip_model, clip_proc, bge)
        pmax = [float(predict(u, v, t, eqn[i], opt_emb).max()) for i in range(len(negs))]
        top = [options[int(np.argmax(predict(u, v, t, eqn[i], opt_emb)))] for i in range(len(negs))]
        print(f"negatives(域外,diagnostic): {len(negs)} 例 max_prob mean={np.mean(pmax):.3f} "
              f"min={np.min(pmax):.3f}  top={{{', '.join(f'{o}:{top.count(o)}' for o in set(top))}}}")
    return hits, len(cases)


# ------------------------------------------------------------------ serve

class MMJev:
    def __init__(self, domain, data_root, out_dir, clip_dir, embedder_spec, kb_dir=None):
        d = bundle_dir_for(out_dir, domain)
        z = np.load(d / "head.npz", allow_pickle=True)
        self.u, self.v, self.t = z["U"], z["V"], float(z["T"])
        self.opt_emb, self.options = z["opt_emb"], [str(o) for o in z["options"]]
        self.bundle = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
        self.clip_model, self.clip_proc, self.emb = get_encoders(clip_dir, embedder_spec)
        self.reg = None
        if kb_dir and Path(kb_dir, domain).is_dir():
            self.reg = KBRegistry(embedder=self.emb, root=kb_dir)
            self.reg.load(domain, domain)

    def decide(self, image, state, question, options=None, top_k=4):
        options = options or self.options
        try:
            idx = [self.options.index(o) for o in options]
        except ValueError as e:
            raise ValueError(f"unknown option: {e.args[0]}; this mm-JEV covers {self.options}")
        q_text = f"{question}\n{state}"
        if self.reg is not None:
            hits = self.reg.search(q_text, top_k=top_k)
            if hits:
                q_text = "\n".join(h["text"] for h in hits) + "\n" + q_text
        img_emb = embed_images(self.clip_model, self.clip_proc, [read_image_ref(image)])[0]
        q = l2n(np.concatenate([img_emb, np.asarray(self.emb.embed([q_text])[0],
                                                     dtype=np.float64)]))
        p = predict(self.u, self.v, self.t, q, self.opt_emb[idx])
        order = np.argsort(-p)
        return [{"label": chr(ord("A") + i), "prob": float(p[i]), "text": options[i]}
                for i in order]


def serve(domain, data_root, out_dir, clip_dir, embedder_spec, kb_dir, port):
    mj = MMJev(domain, data_root, out_dir, clip_dir, embedder_spec, kb_dir)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/health":
                self._reply(200, {"ok": True, "model": f"mm-jev:{domain}"})
            elif path == "/kb/list" and mj.reg is not None:
                self._reply(200, mj.reg.list())
            else:
                self.send_error(404)

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            try:
                if path == "/decide":
                    n = int(self.headers.get("Content-Length", 0))
                    req = json.loads(self.rfile.read(n) or b"{}")
                    if not req.get("image"):
                        self._reply(400, {"error": "multimodal /decide needs an 'image' "
                                                  "(path / http URL / data URL)"})
                        return
                    if req.get("kind", "choice") != "choice":
                        self._reply(400, {"error": "mm-JEV serves kind=choice"})
                        return
                    t0 = time.time()
                    dist = mj.decide(req["image"], req.get("state", ""), req.get("question", ""),
                                     req.get("options") or None, req.get("kb_top_k", 4))
                    top = dist[0]
                    self._reply(200, {"answer": top["label"], "prob": top["prob"],
                                      "distribution": dist,
                                      "latency_ms": round((time.time() - t0) * 1000, 1),
                                      "kb": [domain] if mj.reg is not None else [],
                                      "model": f"mm-jev:{domain}"})
                else:
                    self.send_error(404)
            except ValueError as e:
                self._reply(400, {"error": str(e)})

        def log_message(self, *a):
            pass

    print(f"mm-JEV [{domain}] options={mj.options} on http://0.0.0.0:{port}/decide "
          f"(CLIP+{mj.emb.__class__.__name__} frozen, r{RANK} head, T={mj.t:.2f})",
          file=sys.stderr, flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", metavar="DOMAIN", help="从 mm-data/<DOMAIN>/ 训练并落盘")
    ap.add_argument("--eval", metavar="DOMAIN", help="跑 eval.jsonl 出分类报告")
    ap.add_argument("--data", default="mm-data", type=Path, help="数据集根目录")
    ap.add_argument("--clip", default=CLIP_DIR_DEFAULT, help="Chinese-CLIP 模型目录")
    ap.add_argument("--embedder", default="llama:http://127.0.0.1:8910")
    ap.add_argument("--out", default="mini-jevs", type=Path, help="bundle 输出目录")
    ap.add_argument("--kb-dir", default=None, help="serve 时的 KB 根目录(可选)")
    ap.add_argument("--domain", help="serve 这个域")
    ap.add_argument("--serve", type=int, metavar="PORT")
    args = ap.parse_args()
    if args.build:
        build(args.build, args.data, args.clip, args.embedder, args.out)
    elif args.eval:
        evaluate(args.eval, args.data, args.out, args.clip, args.embedder)
    elif args.serve and args.domain:
        serve(args.domain, args.data, args.out, args.clip, args.embedder,
              args.kb_dir, args.serve)
    else:
        ap.error("--build DOMAIN / --eval DOMAIN / --domain X --serve PORT")


if __name__ == "__main__":
    main()
