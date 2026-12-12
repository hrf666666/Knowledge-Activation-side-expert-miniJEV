# iluvatar-experts-gen

**中文 · [English](README.md)**

一个**生产工具箱**:把你自己的文档变成运行中 LLM 服务里可热插拔的领域专家与毫秒级决策头——
知识库换上换下不停机、专家放进目录即上线、决策由冻结编码器直接给出。你带 numpy 和自己的
模型端点,生产交给这套工具。

## 方法一页图解

```
  kb/<domain>/            ┌──────────── 专家工厂 tools/expert_factory.py(约 1 分钟)─────────────┐
  你的文档           ──►  │ 切块 ─► 蒸馏问答对(你的 chat 端点) ─► 训练路由头(纯 numpy)          │
  (.md/.txt/…)            │       ─► 起草并评分两张专家卡,择优发布                              │
                          └────────────────────────────────────────────────────────────────────┘
                                            │  experts/<domain>/  bundle.json + router.npz + qa.jsonl
                                            ▼  (运行时热挂载,不重启任何服务)
  用户提问 ─► 聊天网关 ─► 各专家路由头是否命中? ─► 专家卡作为 system 人设前置
              (tools/     ─► 从该专家的 KB 取 top-k 片段注入提示 ─► 转发 llama-server
               chat_kb_gateway.py)

  mini-JEV(边缘决策,推理回路里没有 LLM):
      教师标注(/decide 网关) ─► 拟合  score(option) = (U·e_query) · (V·e_option)
      U、V 为 冻结编码器 之上的 dim×64 双线性头,numpy 拟合(tools/mini_jev.py)
      以 ~25–30 ms 输出与决策网关同形状的 /decide —— 网关的"专家选择器"也是一颗 mini-JEV
```

一个**专家 bundle** = 一张职责*卡*(system 人设)+ 一个训练好的*路由头*(该不该由我回答?)+
它所前置的知识库。bundle 就是几个文件;文件出现在被监视的目录里,专家即上线。换知识库是
一条 POST,进行中的请求仍持有它们各自的快照,不会读到一半被换掉。

## 你需要准备什么

- **numpy** —— 工具箱自身唯一的硬依赖(`pip install numpy`)。
- **你自己的 llama-server 兼容端点** —— 工具只讲 HTTP:`/v1/chat/completions` 当教师/写手,
  `/v1/embeddings` 做语义嵌入。llama.cpp 的 `llama-server`、vLLM 或任何 OpenAI 形状的服务
  都行;起服务的具体命令见 [docs/getting-started.md](docs/getting-started.md)。
- **可选,仅加速卡路线**:torch + transformers(LoRA 训练另需 peft)、一块 CUDA 卡或
  天数智芯 CoreX pod。

每个工具需要哪种端点,都在它自己的 `--help` 里写明。

## 路线

| 路线 | 你提供 | 入口 |
|---|---|---|
| **生产真专家** | chat 端点 + embedding 端点 + 一个文档目录 | `tools/expert_factory.py build` → 挂到 `/v1/experts` 热插拔 |
| **加速卡** | GPU(天数 CoreX pod 或任意 CUDA 机器)+ torch/transformers | mini-JEV 教师管线(`tools/mini_jev.py`)、多模态 mini-JEV(`tools/multimodal_jev.py`)、MoE 剖析/手术、LoRA 热加载 —— `scripts/setup-iluvatar.sh` → `scripts/start-expert-services.sh`,运维手册见 [docs/iluvatar-ops.md](docs/iluvatar-ops.md) |
| 只看网关机制(代码事实,与模型无关) | 只有 numpy | `bash examples/demo_lexical.sh` —— 服务层(KB 热加载/切换/检索)跑在内置确定性 `LexicalEmbedder` 上 |

demo 跑的是**真**服务代码;生产级的检索质量来自把同一个网关指向真实 embedding 端点
(`--kb-embedder llama:http://…`)。

## Quickstart

```bash
# 0) 唯一必装依赖,在仓库根目录
pip install numpy

# 1) 起网关(检索/热插拔立即可用,不需要模型)
python3 tools/chat_kb_gateway.py --upstream http://127.0.0.1:9 \
    --port 8960 --kb-dir kb --kb ecom-support

# 2) 列出已加载的知识库与当前激活集
curl -s localhost:8960/v1/kbs | python3 -m json.tool

# 3) 热加载另一个 KB 并切换激活集(不停服)
curl -s localhost:8960/v1/kbs -X POST -H 'Content-Type: application/json' \
     -d '{"name": "banking", "source": "banking"}'
curl -s localhost:8960/v1/kbs/swap -X POST -H 'Content-Type: application/json' \
     -d '{"active": ["banking"]}'

# 4) 单独检索一次
curl -s localhost:8960/v1/kbs/banking/search -X POST -H 'Content-Type: application/json' \
     -d '{"query": "信用卡挂失", "top_k": 2}'

# 5) 从你的文档生产一个专家 —— 用你自己的 chat(:8902)与 embedding(:8910)端点;
#    若先用 lexical 嵌入器,去掉 --kb-embedder
python3 tools/expert_factory.py build my-domain --source kb/ecom-support \
    --llm http://127.0.0.1:8902 --kb-embedder llama:http://127.0.0.1:8910 --out experts

# 6) 不重启挂载:让网关盯住产出目录(或运行中直接 POST 挂载)
python3 tools/chat_kb_gateway.py --upstream http://127.0.0.1:8902 --port 8961 \
    --kb-dir kb --expert-dir experts
curl -s localhost:8961/v1/experts | python3 -m json.tool
curl -s localhost:8961/v1/experts/swap -X POST -H 'Content-Type: application/json' \
     -d '{"active": ["my-domain"]}'
```

聊天与 llama-server 的 `/v1/chat/completions` 完全同形——网关注入检索结果(与被选中专家
的卡)后原样转发,流式也一样。

## API 一览

| 端点 | 方法 | 作用 |
|---|---|---|
| `/v1/kbs` | GET | 列出已加载 KB 与激活集 |
| `/v1/kbs` | POST | 加载 KB:`{"name", "source", "chunk_size"?, "overlap"?}` |
| `/v1/kbs/<name>` | DELETE | 卸载 KB |
| `/v1/kbs/swap` | POST | 切换激活集:`{"active": ["name", …]}`(空数组 = 全部拔下) |
| `/v1/kbs/<name>/reload` | POST | 从源目录重建 KB |
| `/v1/kbs/<name>/search` | POST | 独立检索:`{"query", "top_k"?, "image"?}` |
| `/v1/experts` | GET | 列出专家(实时自动发现 `--expert-dir` 下的新 bundle) |
| `/v1/experts` | POST | 挂载 bundle:`{"name"}` 或 `{"bundle_dir"}` |
| `/v1/experts/<name>` | DELETE | 卸载专家 |
| `/v1/experts/swap` | POST | 切换激活专家 |
| `/decide` | POST | 决策网关(`tools/jev_decide.py`、`tools/mini_jev.py`、`tools/multimodal_jev.py`):`{"kind":"choice","state","question","options"}` → 标签 + 分布 |
| 其余任意路径 | * | 原样转发上游模型服务器(`/v1/chat/completions`、`/health`、…) |

请求级覆盖字段:chat/decide 请求上的 `"kb": "名字" | ["a","b"] | "auto" | false` 与
`"kb_top_k": 1..32`;chat 请求上另有 `"expert": "名字" | false`。

## 本仓库附带什么

本仓库只附带**工具与输入示例——不含任何预训练产物**。你对外服务的每一个 bundle,
都是你用这套工具从自己的文档现产出来的。

- `kb/` —— **七个示例文档目录**(ecom-support、banking、cloud-ops、manufacturing、
  civil-law、criminal-law、facility-cooling):输入示例,让你第一分钟就有东西喂给工厂。
  正式使用请换成你自己的文档。
- `tools/`、`serve/` —— 生产工具(工厂、网关、mini-JEV、多模态、MoE)。
- `tests/` —— 工具箱代码自身的离线质量门禁(`pytest`)。
- `scripts/`、`iluvatar/`、`bin/` —— 全栈启动脚本、CoreX 工具链垫片、显卡健康探针。
- `docs/` —— 上手教程、架构说明(含所有产物的 schema)、硬件运维手册。

产出位置由你决定:`experts/`(工厂默认 `--out`)与 `mini-jevs/`(mini-JEV bundle)由你的
运行创建,`kb-cache/` 是可重建的 KB 缓存——皆可随时删除、不入库。

## 目录说明

```
serve/knowledge.py          可热插拔知识库引擎(切块、嵌入器、注册表、快照)
serve/clip_server.py        Chinese-CLIP 图像编码常驻小服务(可选,需 torch)
tools/chat_kb_gateway.py    聊天网关:在 llama-server 前热插拔 KB 与专家
tools/jev_decide.py         JEV 决策网关(/decide),支持 KB 热接地
tools/expert_factory.py     文档目录 → 训练好的专家 bundle(约 1 分钟)
tools/mini_jev.py           mini-JEV 工厂 + 服务(冻结编码器 + 秩 64 双线性头)
tools/multimodal_jev.py     图片+文字 mini-JEV(Chinese-CLIP + 文本编码器)
tools/jev_distill.py        把小基座 LLM 蒸馏成决策专家(无反向传播)
tools/e1_quality.py         生成案例的质量门禁
tools/mm_build_dataset.py   多模态 mini-JEV 的种子化静态数据集构建
tools/mm_ticket_images.py   确定性合成工单图片渲染器
tools/moe_profile.py        MoE 路由门剖析器(离线,CPU)
tools/moe_surgery.py        GGUF 离线手术:层前缀裁剪、专家删减、重编号
tools/law_decisions.py      法律决策案例生成器(拒绝采样)
examples/demo_lexical.sh    最小网关演示:KB 热加载/切换/检索
tests/test_smoke.py         离线 pytest 套件(检索、切块、路由、热挂载)
kb/                         示例输入文档(7 个域)
scripts/                    环境安装 + 全栈启动脚本
iluvatar/, bin/             CoreX 工具链垫片与显卡健康探针
docs/                       上手教程、架构说明、硬件运维手册
```

## 文档

- [docs/getting-started.md](docs/getting-started.md) —— 从你自己的一个文档目录到上线一个
  专家,含怎么起 llama-server 兼容的 chat/embedding 端点。
- [docs/architecture.md](docs/architecture.md) —— 管线数据流、所有产物的 schema,以及网关
  如何消费这些产物。
- [docs/iluvatar-ops.md](docs/iluvatar-ops.md) —— 天数智芯 BI-V150 pod 上的实测运维手册
  (显卡健康、CoreX 坑、构建命令)。

## 许可证

Apache-2.0 —— 见 [LICENSE](LICENSE)。
