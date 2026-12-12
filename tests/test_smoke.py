"""tests/test_smoke.py — offline smoke tests for the hot-pluggable expert stack.

Everything here runs on CPU with numpy only (the LexicalEmbedder route): no model,
no GPU, no network. The expert-factory case stubs the LLM endpoint, so the router
head is trained on synthetic embeddings through the real pure-numpy path.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.knowledge import LexicalEmbedder, KBRegistry, chunk_text, ingest  # noqa: E402
from tools import expert_factory  # noqa: E402
from tools.chat_kb_gateway import ExpertHub  # noqa: E402
from tools.e1_quality import filter_cases, is_usable_text  # noqa: E402


# --------------------------------------------------------------------------- embedder

def test_lexical_embedder_is_deterministic():
    """Same input -> the same L2-normalized vector, byte for byte (blake2b hashing,
    not Python's salted hash) — this is what makes KB caches reusable across runs."""
    emb = LexicalEmbedder()
    texts = ["退货政策：七天无理由退货，运费由商家承担。",
             "kubectl scale adjusts the number of pod replicas."]
    a, b = emb.embed(texts), emb.embed(texts)
    assert a.dtype == np.float32 and a.shape == (2, LexicalEmbedder.dim)
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)          # rows are L2-normalized
    # a different text lands on a different (non-proportional) vector
    other = emb.embed(["价保规则：降价后可申请补差。"])
    assert not np.allclose(a[0], other[0])


# --------------------------------------------------------------------------- ingest / chunking

def _long_paragraph() -> str:
    """One paragraph well past the 900-char chunk size, made of numbered sentences."""
    return "".join(f"这是第{i:03d}句话,包含一些用于填充的中文内容,编号{i:03d}。" for i in range(120))


def test_chunk_text_size_and_overlap():
    """chunk_text(900/140): hard cuts at <=900 chars per chunk, and consecutive chunks
    overlap by exactly `overlap` characters (capped at 120) so boundary-crossing
    facts are retrievable from either side."""
    chunks = chunk_text(_long_paragraph())
    assert max(len(c) for c in chunks) <= 900
    assert len(chunks) == 5                                   # 4 x 900 + a 250-char tail for this input
    for prev, nxt in zip(chunks, chunks[1:]):                 # the tail of chunk i IS the head of chunk i+1
        assert nxt.startswith(prev[-120:])


def test_chunk_text_keeps_whole_paragraphs():
    text = "短段落一,讲的是退货流程。\n\n短段落二,讲的是价保时限。\n\n短段落三,讲的是发票开具。"
    assert chunk_text(text) == ["短段落一,讲的是退货流程。", "短段落二,讲的是价保时限。",
                                "短段落三,讲的是发票开具。"]


def test_ingest_chunk_boundaries(tmp_path):
    """ingest() runs chunk_text per file: a long .md becomes the same chunk sequence,
    and each chunk keeps its source file name."""
    doc = tmp_path / "long.md"
    doc.write_text(_long_paragraph(), encoding="utf-8")
    chunks = ingest(doc)
    assert [c["source"] for c in chunks] == ["long.md"] * len(chunks)
    assert len(chunks) == 5
    assert chunks[1]["text"].startswith(chunks[0]["text"][-120:])


# --------------------------------------------------------------------------- registry swap

def test_registry_swap_switches_retrieval(tmp_path):
    """After a swap the default (active-set) retrieval answers from the NEW active KB
    only — the classic hot-swap behaviour, verified with two disjoint toy KBs."""
    shop, ops = tmp_path / "shop", tmp_path / "ops"
    shop.mkdir()
    ops.mkdir()
    (shop / "a.md").write_text("退货政策：七天无理由退货，运费由商家承担。", encoding="utf-8")
    (ops / "b.md").write_text("云主机调度：节点负载超过85%触发迁移。", encoding="utf-8")
    reg = KBRegistry()                                        # defaults to the lexical embedder
    reg.load("shop", shop)
    reg.load("ops", ops)

    reg.swap("shop")
    assert reg.snapshot_names() == ("shop",)
    hits = reg.search("退货 运费", top_k=1)
    assert hits and hits[0]["kb"] == "shop"

    reg.swap("ops")
    hits = reg.search("节点 负载 迁移", top_k=1)
    assert hits and hits[0]["kb"] == "ops"

    reg.swap([])                                              # unplug everything -> no default retrieval
    assert reg.snapshot_names() == ()
    assert reg.search("退货 运费") == []

    with pytest.raises(KeyError):                             # swapping to an unknown KB is an error
        reg.swap("missing")


# --------------------------------------------------------------------------- expert factory

@pytest.fixture()
def stub_llm(monkeypatch):
    """Replace the LLM endpoint with a canned responder so expert_factory.build runs
    its REAL ingest/router/card-grading path without any model."""
    def fake_llm_chat(base, messages, max_tokens=220, temperature=0.3, timeout=300.0):
        content = messages[0]["content"]
        if "只输出 JSON" in content:                           # stage 1: distill a QA pair
            return '{"question": "每月的资费标准是多少钱", "answer": "每月资费十元"}'
        if "完全无关的问题" in content:                        # stage 2: off-domain negatives
            return "\n".join(f"与领域无关的问题{i}：明天天气如何" for i in range(15))
        if "只输出领域名" in content:                          # stage 3: card domain naming
            return "测试域"
        if "专家系统提示" in content:                          # stage 3: card body
            return "1. 要点一\n2. 要点二"
        if "概括以下资料所属领域" in content:                  # stage 4: one-line anchor
            return "测试域：覆盖资费与计费流程"
        return "ok"
    monkeypatch.setattr(expert_factory, "llm_chat", fake_llm_chat)


def test_expert_factory_router_head_shapes(tmp_path, stub_llm):
    """Synthetic QA -> the shipped bundle: router.npz carries W (dim x classes) and
    b (classes,) for the embedder's dimension, plus the class names incl. off-domain."""
    source = tmp_path / "kb-toy"
    source.mkdir()
    for i in range(6):                                        # >= 5 chunks so distill yields enough pairs
        (source / f"doc{i}.md").write_text(
            f"资费标准说明{i}。每月资费为十元,超出部分按量计费,流程见官网。", encoding="utf-8")
    bundle = expert_factory.build("kb-toy", source, "http://stub", LexicalEmbedder(),
                                  tmp_path, negatives="generic")
    out = tmp_path / "kb-toy"
    z = np.load(out / "router.npz", allow_pickle=True)
    w, b, classes = z["W"], z["b"], [str(c) for c in z["classes"]]
    assert w.shape == (LexicalEmbedder.dim, 2)                # one column per class
    assert b.shape == (2,)
    assert classes == ["kb-toy", "off-domain"]                # own class + synthesized negatives
    # the same artifacts are described by bundle.json / qa.jsonl / metrics.json
    assert bundle["name"] == "kb-toy" and bundle["metrics"]["router"]["classes"] == classes
    qa = [json.loads(l) for l in (out / "qa.jsonl").read_text(encoding="utf-8").splitlines() if l]
    assert all(set(q) >= {"question", "answer", "split"} for q in qa)
    assert {q["split"] for q in qa} == {"train", "test"}
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["router"]["iters"] == expert_factory.ROUTER_ITERS


def test_expert_hub_hot_discovery(tmp_path, stub_llm):
    """The production loop end to end, offline: factory output lands in a watched
    directory -> the gateway's ExpertHub autodiscovers, mounts and activates it
    (bundle card + router row + its KB) without any restart."""
    kb_src = tmp_path / "kb-src"
    kb_src.mkdir()
    for i in range(6):
        (kb_src / f"doc{i}.md").write_text(
            f"资费标准说明{i}。每月资费为十元,超出部分按量计费,流程见官网。", encoding="utf-8")
    out = tmp_path / "experts"                              # the factory's output dir
    expert_factory.build("kb-toy", kb_src, "http://stub", LexicalEmbedder(), out,
                         negatives="generic")

    reg = KBRegistry(root=kb_src)
    hub = ExpertHub(reg, reg.embedder)
    hub.expert_root = out
    hub.scan()                                              # the live autodiscovery pass
    assert "kb-toy" in hub.experts
    assert hub.active == ("kb-toy",)                        # a discovered bundle self-activates
    listing = hub.list()
    assert listing["experts"][0]["name"] == "kb-toy"
    assert listing["experts"][0]["metrics"]["classes"] == ["kb-toy", "off-domain"]
    # the mounted expert fronts its KB under the same name
    assert reg.snapshot(("kb-toy",))[0].name == "kb-toy"
    # explicit swap / unload round-trip
    hub.swap("kb-toy")
    hub.unload("kb-toy")
    assert hub.active == () and "kb-toy" not in hub.experts


def test_train_router_min_dimensions():
    """The pure-numpy head trains: any (n, d) pool yields (d, k)/(k,) parameters and a
    softmax that sums to one on every row."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 32)).astype(np.float32)
    y = np.asarray([0, 1] * 6)
    w, b = expert_factory.train_router(x, y, 2)
    assert w.shape == (32, 2) and b.shape == (2,)
    p = expert_factory.softmax(x @ w + b)
    assert p.shape == (12, 2) and np.allclose(p.sum(axis=1), 1.0)


# --------------------------------------------------------------------------- e1 quality gates

def test_is_usable_text_rejects_degenerate_output():
    assert not is_usable_text("哈哈哈哈哈哈哈哈哈哈哈哈哈")          # one character repeated
    assert not is_usable_text("太短了")                              # < 15 characters after whitespace strip
    assert not is_usable_text("abababababababababababababababab")    # tiny alphabet
    assert not is_usable_text("=========!!!!!!!!========")           # mostly non-informative punctuation
    assert is_usable_text("用户反馈订单在支付时提示超时,金额129元,要求核实扣款状态并退款处理。")


def test_filter_cases_conflicts_duplicates_and_bad_teachers():
    options = ["A", "B"]
    state_pay = "订单支付超时,金额129元,请核实扣款状态并及时退款处理。"
    state_ship = "另一条完全不同的工单描述,涉及物流地址修改请求。"
    state_conflict = "会员积分过期未提示,客户投诉要求补偿相应积分。"
    cases = [
        {"state": state_pay, "options": options, "teacher": {"label": 0, "weight": 1.0}},
        # a same-state pair that disagrees: the WHOLE group is dropped
        {"state": state_conflict, "options": options, "teacher": {"label": 0, "weight": 1.0}},
        {"state": state_conflict, "options": options, "teacher": {"label": 1, "weight": 1.0}},
        {"state": state_ship, "options": options, "teacher": {"label": 0, "weight": 1.0}},
        {"state": state_ship, "options": options, "teacher": {"label": 0, "weight": 1.0}},  # dup -> deduped
        {"state": "账号被盗后异地登录,需要立即冻结账号并重置密码保护资产。",
         "options": options, "teacher": {"label": 0, "weight": -1.0}},  # non-positive weight -> invalid
        {"state": "APP打开就闪退,重启也不行,已经影响正常下单,请尽快处理。",
         "options": options, "teacher": {"label": 5, "weight": 1.0}},   # label out of range -> invalid
    ]
    out, stats = filter_cases(cases, options)
    assert [c["state"] for c in out] == [state_pay, state_ship]
    assert stats["conflicting_duplicates"] == 2
    assert stats["duplicates"] == 1
    assert stats["invalid_teacher"] == 2
    assert stats["labels"] == {"A": 2}
