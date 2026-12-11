# iluvatar-experts-gen

**中文 · [English](README.md)**

把一个文件夹的文档变成运行中 LLM 服务的**可插拔领域专家**：知识库热插拔、专家热挂载、毫秒级决策,
全程不停机、不重启。零依赖路线只用到 numpy;模型只在你主动引入的地方才出现。

## 方法一页图解

```
  kb/<domain>/            ┌──────────── 专家工厂 tools/expert_factory.py(约 1 分钟)─────────────┐
  纯文档(.md/.txt/…) ──►  │ 切块 ─► 蒸馏问答对(教师 LLM) ─► 训练路由头(纯 numpy)                │
                          │       ─► 起草并评分两张专家卡,择优发布                              │
                          └────────────────────────────────────────────────────────────────────┘
                                            │  experts/<domain>/  bundle.json + router.npz + qa.jsonl
                                            ▼  (运行时热挂载,不重启任何服务)
  用户提问 ─► 聊天网关 ─► 各专家路由头是否命中? ─► 专家卡作为 system 人设前置
              (tools/     ─► 从该专家的 KB 取 top-k 片段注入提示 ─► 转发 llama-server
               chat_kb_gateway.py)

  mini-JEV(边缘决策,推理回路里没有 LLM):
      教师标注(JEV 网关 /decide) ─► 拟合  score(option) = (U·e_query) · (V·e_option)
      U、V 为 冻结编码器 之上的 dim×64 双线性头,numpy 拟合(tools/mini_jev.py)
      以 ~25–30 ms 输出与 jev_decide 相同形状的 /decide —— 网关的"专家选择器"也是一颗 mini-JEV
```

一个**专家 bundle** = 一张职责*卡*(system 人设)+ 一个训练好的*路由头*(该不该由我回答?)+
它所前置的知识库。bundle 就是几个文件;文件出现在被监视的目录里,专家即上线。换知识库是
一条 POST,进行中的请求仍持有它们各自的快照,不会读到一半被换掉。

## 三条上手路线

按手头条件选择,每条路线自成一体。

| 路线 | 需要 | 得到 | 入口 |
|---|---|---|---|
| **零依赖** | `pip install numpy` | 网关 + KB 热插拔 + 检索 + 专家热挂 + 测试,全部离线(内置 `LexicalEmbedder`,确定性,无模型) | `bash examples/demo_lexical.sh` |
| **标准** | 任一 llama-server 兼容的 **chat** 与 **embedding** 端点(llama.cpp、vLLM 等均可) | `expert_factory` 约 1 分钟把一个文档目录变成训练好的专家 bundle | [docs/getting-started.md](docs/getting-started.md) |
| **加速卡** | 以上再加 GPU(天数智芯 CoreX pod 或任意 CUDA 机器)与 torch/transformers | mini-JEV 教师管线、多模态 mini-JEV(Chinese-CLIP)、MoE 剖析/手术、LoRA 热加载 | `scripts/setup-iluvatar.sh` → `scripts/start-expert-services.sh`,[docs/iluvatar-ops.md](docs/iluvatar-ops.md) |

零依赖路线跑的是**真**服务代码:网关、KB 注册表与专家中枢并不关心嵌入器是词面的。

## Quickstart(六步)

```bash
# 0) 唯一必装依赖,在仓库根目录
pip install numpy

# 1) 用内置 lexical 嵌入器起网关(不需要任何模型)
python3 tools/chat_kb_gateway.py --upstream http://127.0.0.1:9 \
    --port 8960 --kb-dir kb --kb ecom-support --expert-dir experts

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

# 5) 造一个真正的专家(需要 :8902 有 chat 端点、:8910 有 embedding 端点;
#    若先用 lexical 嵌入器,去掉 --kb-embedder 即可 —— 见 docs/getting-started.md)
python3 tools/expert_factory.py build ecom-support --source kb/ecom-support \
    --llm http://127.0.0.1:8902 --kb-embedder llama:http://127.0.0.1:8910 --out experts

# 6) 网关会热发现新专家 —— 也可以显式挂载
curl -s localhost:8960/v1/experts | python3 -m json.tool
curl -s localhost:8960/v1/experts/swap -X POST -H 'Content-Type: application/json' \
     -d '{"active": ["ecom-support"]}'
```

聊天与 llama-server 的 `/v1/chat/completions` 完全同形(网关注入检索结果后原样转发,
流式也一样)—— 第 4 步说的 chat 调用需要真实上游模型;上面其余步骤都不需要。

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

## 本仓库附带什么(以及不附带什么)

已提交、开箱即用:

- **7 个知识库**(`kb/` 下:ecom-support、banking、cloud-ops、manufacturing、civil-law、
  criminal-law、facility-cooling)。ecom-support 另带 8 张带旁注 caption 的工单图片,
  供 CLIP 图片索引演示。
- **2 个示例专家 bundle**(`experts/` 下的 civil-law 与 criminal-law,各含 `bundle.json`、
  `router.npz`、`qa.jsonl`、`metrics.json`)。**它们只是小示例(每个仅 5 条蒸馏问答);
  其余领域请用 `tools/expert_factory.py` 自建** —— 这正是设计好的工作流,且全程无需人工标注。
- **3 个 mini-JEV bundle**(`mini-jevs/` 下:ecom-support、cloud-ops、ecom-support-mm),
  冻结编码器 + 双线性头,配好你自己的 embedding/CLIP 端点即可用
  `tools/mini_jev.py --serve` / `tools/multimodal_jev.py --serve` 提供服务。
- `lora/` 下的法律决策头 JSON 与训练/评测数据(模型权重本身不入库),`iluvatar/` 的
  CoreX 工具链垫片,`bin/` 的显卡健康探针,以及运维手册 `docs/iluvatar-ops.md`。

不入库:模型权重(GGUF/HF)、KB 缓存、服务日志 —— 由 `.gitignore` 挡住;请自行重新生成,
或把工具指向你自己的模型。

## 目录说明

```
serve/knowledge.py          可热插拔知识库引擎(切块、嵌入器、注册表、快照)
serve/clip_server.py        Chinese-CLIP 图像编码常驻小服务(可选,需 torch)
tools/chat_kb_gateway.py    聊天网关:在 llama-server 前热插拔 KB 与专家
tools/jev_decide.py         JEV-35B 决策网关(/decide),支持 KB 热接地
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
examples/demo_lexical.sh    零依赖端到端冒烟演示
tests/test_smoke.py         离线 pytest 套件(检索、切块、路由、质量门禁)
kb/                         示例知识库
experts/                    示例专家 bundle(civil-law、criminal-law)
mini-jevs/, mm-data/        示例 mini-JEV bundle 与多模态数据集
lora/                       法律决策头 JSON + 训练/评测数据
scripts/                    环境安装 + 全栈启动脚本
iluvatar/, bin/             CoreX 工具链垫片与显卡健康探针
docs/                       上手教程、架构说明、硬件运维手册
```

## 文档

- [docs/getting-started.md](docs/getting-started.md) —— 从零到第一个专家,含怎么起一个
  llama-server 兼容的 chat/embedding 端点。
- [docs/architecture.md](docs/architecture.md) —— 管线数据流与所有产物的 schema。
- [docs/iluvatar-ops.md](docs/iluvatar-ops.md) —— 天数智芯 BI-V150 pod 上的实测运维手册
  (显卡健康、CoreX 坑、构建命令)。

## 许可证

Apache-2.0 —— 见 [LICENSE](LICENSE)。
