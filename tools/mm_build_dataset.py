#!/usr/bin/env python3
"""tools/mm_build_dataset.py — 生成多模态小 JEV 的静态数据集 mm-data/<domain>/。

图片由 mm_ticket_images 按种子确定性渲染(训练种子 0..7 / 评测种子 1000..1007,
互不相交,评测永远是没见过的渲染);文本池人工撰写,训练/评测不重叠。产物:

    mm-data/<domain>/anchors.json     4 个团队锚点(沿用 PoC 验证过的锚点文本)
    mm-data/<domain>/train.jsonl      16 例/类 × 4 = 64 行 {image,text,label}
    mm-data/<domain>/eval.jsonl       12 例/类 × 4 = 48 行,含同图不同文交叉
    mm-data/<domain>/negatives.jsonl  8 行域外负例 {image,text,label:null}(中性图+闲聊)
    mm-data/<domain>/images/{train,eval}/

    python3 tools/mm_build_dataset.py --domain ecom-support --out ../mm-data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.mm_ticket_images import CLASSES, SLUG, render_ticket

ANCHORS = {
    "billing": "billing: 处理重复扣款、多扣运费、支付渠道异常、退款到账",
    "shipping": "shipping: 处理地址错误、包裹退回、配送延误、偏远地区转寄",
    "technical support": "technical support: 处理APP闪退、无法开机、屏幕坏点、功能异常",
    "account security": "account security: 处理账号被盗、异地登录、密码重置、二次验证失败",
}

TRAIN_TEXTS = {
    "billing": [
        "我的卡被扣了两次同样的钱", "订单多扣了运费怎么退", "支付失败了但钱扣了",
        "重复扣款4299元未退", "银行说商家多扣了", "同一笔订单扣了两次129元",
        "退款说好了但钱没到账", "优惠券没用到还是原价扣款", "花呗和卡同时扣了款",
        "苹果内购重复扣费", "付款页面超时钱却没了", "两张卡各扣了一次钱",
        "拼单重复付款怎么处理", "扣款金额和订单不一致", "免密支付被连续扣了三笔",
        "退款进度显示处理中很久了",
    ],
    "shipping": [
        "我搬家了包裹寄到旧地址", "快递说地址不对退回了", "偏远地区没人配送",
        "包裹延误一周了", "改了地址但没更新", "新地址保存不生效",
        "快递柜超时被退回了", "物流信息三天没更新", "送货上门变成自提点",
        "包裹显示签收但没收到", "转寄额外费用谁承担", "快递员电话打不通",
        "农村地址不给配送", "包裹被放在驿站丢了", "地址填错一个字怎么办",
        "物流卡在中转站不动了",
    ],
    "technical support": [
        "APP一打开就闪退", "手机屏幕有两个坏点", "开机没反应", "功能全部失灵",
        "更新后不能用了", "清除缓存也没用还是崩", "屏幕出现坏点要换货",
        "搜索功能加载不出来", "购物车加不进商品", "优惠券领取按钮点不动",
        "支付页面白屏", "消息通知收不到", "图片加载很慢经常失败", "登录后一直转圈",
        "直播间进不去", "订单详情页打不开",
    ],
    "account security": [
        "账号被别人登了", "异地登录被冻结了", "密码忘了找不回", "二次验证收不到",
        "账号异常消费", "登录记录里有陌生设备", "手机换号收不到验证码",
        "账号密码泄露了怎么办", "登录提示风险要人脸", "账号被莫名注销了",
        "好友收到不是我发的消息", "绑定的邮箱被改了", "账号在陌生设备登录",
        "修改密码后还是被盗", "收到异地登录短信提醒", "账户余额被转走了",
    ],
}

EVAL_TEXTS = {
    "billing": [
        "同一笔订单扣了两次4299元", "多扣的钱什么时候退回来", "重复扣款三个工作日还没到账",
        "支付宝和微信都扣了款", "定金和尾款重复收取", "银行卡盗刷还是重复扣款分不清",
        "账单里出现两笔相同金额", "退款到账金额少了", "预授权扣款没有释放",
        "合并支付重复扣了一单", "会员自动续费扣了两月", "退款被驳回我要申诉",
    ],
    "shipping": [
        "地址没改包裹送错了", "包裹退回到发货方了如何拦截", "改地址要收转寄费合理吗",
        "快递单号查无此包裹", "包裹延误赔付标准是什么", "同城配送超时两天",
        "偏远山区加收运费", "包裹显示派送中一周了", "驿站过期退件流程",
        "收件人电话停机联系不上", "物流轨迹不更新投诉", "错寄到别的城市了",
    ],
    "technical support": [
        "重新安装了两次还是闪退", "安卓12上无法启动", "点击提交订单没反应",
        "页面报错代码0x22", "APP发热严重还卡顿", "深色模式下显示错乱",
        "收藏夹加载失败", "语音搜索没声音", "扫一扫功能黑屏",
        "下单后订单列表空白", "客服窗口消息发不出去", "更新到新版登录闪退",
    ],
    "account security": [
        "发现别人在用我的账号", "异地登录提醒凌晨三点", "验证码短信被拦截收不到",
        "账号被盗刷了礼品卡", "密保问题答案忘了", "账号被锁24小时怎么解",
        "陌生手机号绑定了我账号", "登录地显示外省是不是被盗", "二次验证器丢了",
        "账号头像和昵称被改", "家人账号疑似被电信诈骗", "收到账号注销验证码短信",
    ],
}

NEG_TEXTS = [
    "今天天气怎么样适合爬山吗", "推荐几部好看的科幻电影", "帮我写一个快速排序的Python代码",
    "世界杯决赛是哪两队", "这道红烧肉怎么做好吃", "我想学吉他有什么建议",
    "最近股市行情怎么样", "明天限行尾号是多少",
]

TRAIN_SEEDS = range(0, 8)      # 与评测种子段不相交:评测渲染图训练时从未见过
EVAL_SEEDS = range(1000, 1008)
NEG_SEEDS = range(2000, 2008)


def build(domain: str, out_root: Path):
    if domain != "ecom-support":
        raise SystemExit(f"domain {domain}: 文本池目前只有 ecom-support")
    d = out_root / domain
    (d / "images" / "train").mkdir(parents=True, exist_ok=True)
    (d / "images" / "eval").mkdir(parents=True, exist_ok=True)

    for kind in CLASSES:
        for s in TRAIN_SEEDS:
            render_ticket(kind, s).save(d / "images" / "train" / f"{SLUG[kind]}_{s}.png")
        for s in EVAL_SEEDS:
            render_ticket(kind, s).save(d / "images" / "eval" / f"{SLUG[kind]}_{s}.png")
    for s in NEG_SEEDS:
        render_ticket("neutral", s).save(d / "images" / "eval" / f"neutral_{s}.png")

    def rows(texts, seeds, split):
        out = []
        for kind in CLASSES:
            ts, ss = texts[kind], list(seeds)
            for i, t in enumerate(ts):          # 12 条文 × 8 张图 → 自然出现同图不同文
                out.append({"image": f"images/{split}/{SLUG[kind]}_{ss[i % len(ss)]}.png",
                            "text": t, "label": kind})
        return out

    (d / "anchors.json").write_text(
        json.dumps(ANCHORS, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(d / "train.jsonl", "w", encoding="utf-8") as f:
        for r in rows(TRAIN_TEXTS, TRAIN_SEEDS, "train"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(d / "eval.jsonl", "w", encoding="utf-8") as f:
        for r in rows(EVAL_TEXTS, EVAL_SEEDS, "eval"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(d / "negatives.jsonl", "w", encoding="utf-8") as f:
        for t, s in zip(NEG_TEXTS, NEG_SEEDS):
            f.write(json.dumps({"image": f"images/eval/neutral_{s}.png",
                                "text": t, "label": None}, ensure_ascii=False) + "\n")
    print(f"[done] {d}/  train=64 eval=48 negatives=8  images={8 * 4 * 2 + 8}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", default="ecom-support")
    ap.add_argument("--out", default="../mm-data", type=Path)
    a = ap.parse_args()
    build(a.domain, a.out)


if __name__ == "__main__":
    main()
