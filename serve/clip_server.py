#!/usr/bin/env python3
"""serve/clip_server.py — Chinese-CLIP 图像编码常驻小服务(对应 README 生产拓扑"卡1 预留 CLIP"位)。

与 :8910 的 bge-m3 嵌入器同款用法,但收图片:POST /embed {"image": 路径|http URL|data URL}
或 {"images": [...]},返回 L2 归一化的 512 维视觉嵌入。KB 的图片索引(文搜图/图搜图)
和网关的带图请求都走它;多模态小 JEV 的 serve 模式也复用同一份 CLIP 权重思路。

    LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/iluvatar/lib64:/usr/local/openmpi/lib \
    CUDA_VISIBLE_DEVICES=1 python3 serve/clip_server.py --clip models/chinese-clip --port 8915
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.multimodal_jev import CLIP_DIR_DEFAULT, embed_images, read_image_ref

_model = _proc = None


def get_clip():
    global _model, _proc
    if _model is None:
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor
        _model = ChineseCLIPModel.from_pretrained(_clip_dir, torch_dtype=torch.float32)
        _proc = ChineseCLIPProcessor.from_pretrained(_clip_dir)
        _model.eval()
    return _model, _proc


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0].rstrip("/") == "/health":
            self._reply(200, {"ok": True, "model": "chinese-clip", "dim": 512})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.split("?")[0].rstrip("/") != "/embed":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            refs = req.get("images") or ([req["image"]] if req.get("image") else [])
            if not refs:
                self._reply(400, {"error": "need 'image' or 'images'"})
                return
            import numpy as np
            imgs = [read_image_ref(r) for r in refs]
            embs = embed_images(*get_clip(), imgs)
            embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-9)
            self._reply(200, {"embeddings": embs.tolist(), "dim": int(embs.shape[1]),
                              "count": len(refs)})
        except Exception as e:  # noqa: BLE001 — a bad image must not kill the server
            self._reply(400, {"error": str(e)})

    def log_message(self, *a):
        pass


def main():
    global _clip_dir
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default=CLIP_DIR_DEFAULT, help="Chinese-CLIP 模型目录")
    ap.add_argument("--port", type=int, default=8915)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    _clip_dir = a.clip
    get_clip()                                          # fail fast at startup, not first request
    print(f"clip-server chinese-clip on http://{a.host}:{a.port}/embed (512-d, L2-normalized)",
          file=sys.stderr, flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
