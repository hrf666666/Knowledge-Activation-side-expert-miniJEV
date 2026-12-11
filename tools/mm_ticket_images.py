#!/usr/bin/env python3
"""tools/mm_ticket_images.py — 种子化合成工单图片(多模态小 JEV 的训练/评测数据源)。

每类工单保留 PoC 里让 CLIP 可分的"签名结构"(账单表格 / 条码快递单 / 报错弹窗 /
安全警告),种子控制版式抖动、配色、字号、金额/错误码取值:同一种子必出同一张图,
训练与评测用不相交的种子段,评测看到的永远是没见过的渲染。

    python3 tools/mm_ticket_images.py --kind billing --seed 3 --out /tmp/one.png
    python3 tools/mm_ticket_images.py --contact-sheet /tmp/sheet.png   # 四类各看几张
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLASSES = ["billing", "shipping", "technical support", "account security"]
SLUG = {"billing": "billing", "shipping": "shipping",
        "technical support": "crash", "account security": "security"}
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def _font(rng, size=None):
    try:
        return ImageFont.truetype(FONT_PATH, size or rng.randrange(13, 19))
    except OSError:
        return ImageFont.load_default()


def _canvas(rng, size, tint):
    scale = rng.choice([1.0, 1.0, 1.15, 0.9])          # 渲染尺寸抖动再缩回,笔画粗细随之变化
    w = max(64, int(size * scale))
    img = Image.new("RGB", (w, w), tint)
    return img, ImageDraw.Draw(img), w


def _finish(img, rng, size):
    img = img.resize((size, size))
    d = ImageDraw.Draw(img)
    for _ in range(rng.randrange(0, 12)):               # 稀疏噪点,模拟截图压缩痕迹
        x, y = rng.randrange(0, size), rng.randrange(0, size)
        c = rng.randrange(120, 220)
        d.point((x, y), fill=(c, c, c))
    return img


def _billing(rng, size):
    img, d, w = _canvas(rng, size, (rng.randrange(232, 244),) * 3)
    f, fb = _font(rng), _font(rng, rng.randrange(15, 20))
    red = (rng.randrange(180, 215), rng.randrange(25, 60), rng.randrange(25, 60))
    gray = (rng.randrange(150, 190),) * 3
    d.text((rng.randrange(18, 30), rng.randrange(10, 22)),
           rng.choice(["订单账单", "支付账单", "交易明细", "扣款记录"]), fill=(60, 60, 60), font=fb)
    amount = rng.choice(["¥129.90", "¥4299.00", "¥899.00", "¥59.90", "¥1999.00", "¥329.00"])
    y0, rh = rng.randrange(34, 48), rng.randrange(24, 34)
    rows = rng.randrange(3, 6)
    for i in range(rows):                               # 表格线 + 重复出现的红色金额
        y = y0 + i * rh
        d.line([(16, y), (w - 16, y)], fill=gray, width=1)
        if i in (1, 2):
            d.text((rng.randrange(20, 28), y + 5), f"{amount} x{i}", fill=red, font=f)
    d.rectangle([14, y0 - 4, w - 14, y0 + rows * rh], outline=(90, 90, 90))
    d.text((rng.randrange(20, 34), y0 + rows * rh + rng.randrange(6, 16)),
           rng.choice(["重复扣款", "多扣款项", "待退款"]), fill=red, font=fb)
    return img


def _shipping(rng, size):
    img, d, w = _canvas(rng, size, (255, rng.randrange(250, 255), rng.randrange(242, 252)))
    f, fb = _font(rng), _font(rng, rng.randrange(15, 20))
    blue = (rng.randrange(0, 60), rng.randrange(0, 80), rng.randrange(160, 230))
    x = rng.randrange(14, 24)
    while x < w - 24:                                   # 条码:黑白条宽由种子驱动
        d.rectangle([x, rng.randrange(14, 24), x + rng.randrange(2, 5), 44], fill=(0, 0, 0))
        x += rng.randrange(3, 7)
    d.text((rng.randrange(20, 30), rng.randrange(66, 84)),
           f"收件: {rng.choice(['旧地址', '王女士', '李先生'])}", fill=blue, font=f)
    d.text((rng.randrange(20, 32), rng.randrange(92, 112)),
           rng.choice(["xx小区3栋", "幸福里7号", "城南大道88号", "中山路120号"]), fill=blue, font=f)
    d.text((rng.randrange(20, 32), rng.randrange(122, 142)),
           rng.choice(["包裹退回", "配送延误", "地址错误"]),
           fill=(rng.randrange(180, 220), 20, 20), font=fb)
    return img


def _crash(rng, size):
    img, d, w = _canvas(rng, size, (rng.randrange(0, 20), rng.randrange(60, 110), rng.randrange(150, 200)))
    f, fb = _font(rng), _font(rng, rng.randrange(16, 22))
    white, pale = (255, 255, 255), (rng.randrange(180, 220),) * 2 + (255,)
    d.text((rng.randrange(22, 40), rng.randrange(48, 66)),
           rng.choice([":( 出错了", "应用无响应", "APP crashed", "运行异常"]), fill=white, font=fb)
    d.text((rng.randrange(24, 40), rng.randrange(88, 104)),
           rng.choice(["正在收集错误信息", "进程已终止", "多次重启失败"]), fill=pale, font=f)
    d.text((rng.randrange(24, 40), rng.randrange(114, 128)),
           rng.choice(["0x00000022", "0xC0000409", "0x80070002", "E_APP_CRASH"]), fill=pale, font=f)
    bw, bh = rng.randrange(84, 120), rng.randrange(18, 26)
    bx, by = (w - bw) // 2 + rng.randrange(-8, 9), rng.randrange(146, 168)
    d.rectangle([bx, by, bx + bw, by + bh], outline=white)
    d.text((bx + 10, by + bh // 2 - 8), rng.choice(["重新启动", "关闭应用", "重试", "反馈"]),
           fill=white, font=f)
    return img


def _security(rng, size):
    img, d, w = _canvas(rng, size, (255, rng.randrange(242, 250), rng.randrange(236, 246)))
    f, fb = _font(rng), _font(rng, rng.randrange(16, 21))
    red = (rng.randrange(190, 220), rng.randrange(25, 65), rng.randrange(25, 65))
    gray = (rng.randrange(90, 130),) * 3
    d.text((rng.randrange(22, 38), rng.randrange(38, 56)),
           rng.choice(["⚠ 异地登录", "⚠ 登录异常", "⚠ 账号风险"]), fill=red, font=fb)
    d.text((rng.randrange(24, 38), rng.randrange(76, 92)),
           f"IP: {rng.randrange(1, 255)}.x.x.x", fill=gray, font=f)
    d.text((rng.randrange(22, 38), rng.randrange(102, 120)),
           rng.choice(["账号已冻结", "建议修改密码", "已锁定登录"]), fill=red, font=fb)
    d.text((rng.randrange(24, 38), rng.randrange(132, 150)),
           rng.choice(["24小时", "1小时", "72小时"]), fill=gray, font=f)
    return img


def _neutral(rng, size):
    """域外负例用:抽象色块图,无任何工单语义。"""
    img, d, w = _canvas(rng, size, (rng.randrange(240, 250),) * 3)
    pal = [(66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53)]
    for _ in range(rng.randrange(3, 7)):
        c = rng.choice(pal)
        x, y = rng.randrange(10, w - 60), rng.randrange(10, w - 60)
        if rng.random() < 0.5:
            d.rounded_rectangle([x, y, x + rng.randrange(28, 60), y + rng.randrange(20, 44)],
                                radius=8, fill=c)
        else:
            r = rng.randrange(10, 26)
            d.ellipse([x, y, x + 2 * r, y + 2 * r], fill=c)
    return img


_RENDER = {"billing": _billing, "shipping": _shipping, "technical support": _crash,
           "account security": _security}


def render_ticket(kind: str, seed: int, size: int = 224) -> Image.Image:
    """kind ∈ CLASSES 或 'neutral';同一 (kind, seed) 永远渲染同一张图。"""
    rng = random.Random(f"{kind}#{seed}")
    fn = _RENDER.get(kind, _neutral)
    return _finish(fn(rng, size), rng, size)


def write_split(out_dir: Path, split: str, kinds, seeds):
    """split ∈ {train, eval}:写 <out>/<split>/<slug>_<seed>.png,返回相对路径列表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind in kinds:
        for s in seeds:
            p = out_dir / split / f"{SLUG.get(kind, kind)}_{s}.png"
            render_ticket(kind, s).save(p)
            paths.append(str(p.relative_to(out_dir.parent)))
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=CLASSES + ["neutral"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="单张图片输出路径")
    ap.add_argument("--contact-sheet", type=Path, help="四类拼图预览")
    a = ap.parse_args()
    if a.contact_sheet:
        sheet = Image.new("RGB", (4 * 224 + 50, 2 * 224 + 30), (250, 250, 250))
        for col, kind in enumerate(CLASSES):
            for row, seed in enumerate((0, 1000)):
                sheet.paste(render_ticket(kind, seed), (col * (224 + 10) + 10, row * (224 + 10) + 10))
        a.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(a.contact_sheet)
        print(f"[ok] {a.contact_sheet}")
    elif a.kind and a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        render_ticket(a.kind, a.seed).save(a.out)
        print(f"[ok] {a.out}")
    else:
        ap.error("--kind K --out P 或 --contact-sheet P")


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------ E6: banking (D5) & manufacturing (D6)

def _bank_transfer(rng, size):
    """转账失败弹窗:转账/汇款类。"""
    img, d, w = _canvas(rng, size, (255, rng.randrange(243, 250), rng.randrange(235, 243)))
    f, fb = _font(rng), _font(rng, rng.randrange(15, 20))
    red = (rng.randrange(190, 220), rng.randrange(30, 60), rng.randrange(30, 60))
    d.rectangle([20, 24, w - 20, 70], outline=red, width=2)
    d.text((rng.randrange(30, 44), rng.randrange(30, 40)), "转账失败", fill=red, font=fb)
    amt = rng.choice(["¥5,000.00", "¥12,800.00", "¥2,350.00", "¥86,000.00"])
    d.text((rng.randrange(28, 40), rng.randrange(84, 96)), f"金额: {amt}", fill=(60, 60, 60), font=fb)
    d.text((rng.randrange(28, 40), rng.randrange(112, 124)),
           rng.choice(["收款方: 张*华 (他行)", "收款方: 李*明 (本行)", "收款卡号: 6222****8734"]),
           fill=(90, 90, 90), font=f)
    d.text((rng.randrange(28, 40), rng.randrange(136, 148)),
           rng.choice(["错误代码: TL-4001", "通道超时,请稍后重试", "对方账户状态异常"]),
           fill=red, font=f)
    d.rectangle([rng.randrange(24, 40), 160, 136, 184], outline=(120, 120, 120))
    d.text((rng.randrange(34, 46), 166), "查看详情", fill=(80, 80, 80), font=f)
    return img


def _bank_freeze(rng, size):
    """风控冻结通知:风控反欺诈类。"""
    img, d, w = _canvas(rng, size, (rng.randrange(250, 256), rng.randrange(240, 248), rng.randrange(236, 244)))
    f, fb = _font(rng), _font(rng, rng.randrange(15, 20))
    red = (rng.randrange(185, 215), 30, 30)
    d.text((rng.randrange(24, 38), rng.randrange(26, 38)), "⚠ 账户临时冻结", fill=red, font=fb)
    d.text((rng.randrange(26, 38), rng.randrange(58, 70)),
           f"检测到异常交易 {rng.randrange(2, 6)} 笔", fill=(90, 90, 90), font=f)
    d.text((rng.randrange(26, 38), rng.randrange(82, 94)),
           rng.choice(["冻结期限: 24小时", "涉及金额: ¥15,600", "触发力控规则 R-07"]),
           fill=(90, 90, 90), font=f)
    d.rectangle([20, rng.randrange(108, 118), w - 20, rng.randrange(148, 158)], fill=(245, 245, 240))
    d.text((rng.randrange(28, 40), rng.randrange(116, 128)), "请勿向陌生账户转账", fill=red, font=fb)
    d.text((rng.randrange(28, 40), rng.randrange(168, 180)), "客服热线 95XXX", fill=(120, 120, 120), font=f)
    return img


def _bank_statement(rng, size):
    """流水对账单:重复扣款/账户服务类。"""
    img, d, w = _canvas(rng, size, (rng.randrange(242, 250),) * 3)
    f, fb = _font(rng), _font(rng, rng.randrange(14, 18))
    gray = (rng.randrange(150, 190),) * 3
    d.text((rng.randrange(22, 34), rng.randrange(14, 24)), "交易明细", fill=(60, 60, 60), font=fb)
    amt = rng.choice(["-¥429.00", "-¥1,299.00", "-¥98.00"])
    y0, rh = rng.randrange(36, 46), rng.randrange(30, 38)
    for i in range(4):
        y = y0 + i * rh
        d.line([(14, y), (w - 14, y)], fill=gray, width=1)
        if i in (1, 2):                              # 重复的两笔
            d.text((rng.randrange(20, 28), y + 6), f"消费 {amt}", fill=(200, 40, 40), font=f)
        else:
            d.text((rng.randrange(20, 28), y + 6),
                   rng.choice(["工资入账", "余额查询", "转账支出"]), fill=(90, 90, 90), font=f)
    d.text((rng.randrange(22, 34), y0 + 4 * rh + 8), "同分钟两笔相同金额", fill=(200, 40, 40), font=fb)
    return img


def _mfg_alarm(rng, size):
    """设备报警面板:电气控制类。"""
    img, d, w = _canvas(rng, size, (24, 24, rng.randrange(26, 34)))
    f, fb = _font(rng), _font(rng, rng.randrange(13, 17))
    d.text((rng.randrange(16, 26), rng.randrange(10, 20)), "CNC-03 报警列表", fill=(255, 200, 60), font=fb)
    codes = [("ALM-401 伺服过热", "255,90,90"), ("ALM-941 系统断电", "255,90,90"),
             ("ALM-204 润滑油压低", "255,200,60"), ("ALM-112 刀库超时", "255,200,60")]
    y = rng.randrange(36, 44)
    for i, (txt, c) in enumerate(codes[:rng.randrange(3, 5)]):
        rgb = tuple(int(x) for x in c.split(","))
        d.rectangle([14, y, w - 14, y + 26], outline=rgb)
        d.text((rng.randrange(20, 28), y + 6), txt, fill=rgb, font=f)
        y += 34
    d.text((rng.randrange(16, 26), rng.randrange(y + 6, y + 16)), "STOP", fill=(255, 90, 90), font=fb)
    return img


def _mfg_gauge(rng, size):
    """仪表指针过红线:机械/温度类。"""
    img, d, w = _canvas(rng, size, (rng.randrange(240, 248),) * 3)
    f = _font(rng)
    cx, cy, r = w // 2 + rng.randrange(-6, 7), 118 + rng.randrange(-6, 7), rng.randrange(66, 78)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(70, 70, 70), width=3)
    d.arc([cx - r, cy - r, cx + r, cy + r], 150, 390, fill=(210, 60, 60), width=4)   # 红区
    import math as _m
    ang = _m.radians(rng.randrange(10, 55))                                           # 指针在红区
    d.line([(cx, cy), (cx + int((r - 12) * _m.cos(ang)), cy - int((r - 12) * _m.sin(ang)))],
           fill=(200, 30, 30), width=4)
    title, val = rng.choice([("主轴温度", "92°C"), ("润滑油压", "0.1MPa"),
                             ("轴承振动", "4.8mm/s")])           # 标题与单位配对
    d.text((cx - 34, rng.randrange(cy + 14, cy + 24)), val, fill=(60, 60, 60), font=f)
    d.text((rng.randrange(24, 36), rng.randrange(26, 36)), title, fill=(90, 90, 90), font=f)
    return img


def _mfg_checklist(rng, size):
    """点检表(异常项红标):润滑保养类。"""
    img, d, w = _canvas(rng, size, (252, rng.randrange(248, 253), rng.randrange(240, 246)))
    f, fb = _font(rng), _font(rng, rng.randrange(14, 18))
    d.text((rng.randrange(22, 32), rng.randrange(12, 22)), "日点检表 2026-11", fill=(60, 60, 60), font=fb)
    items = ["油位视窗 1/2", "气压 0.55MPa", "冷却液浓度 6%", "导轨异响", "皮带张紧"]
    y = rng.randrange(40, 50)
    for i, it in enumerate(items[:rng.randrange(4, 6)]):
        bad = (i == rng.randrange(0, len(items)))
        color = (200, 40, 40) if bad else (60, 60, 60)
        d.rectangle([18, y, 36, y + 16], outline=(110, 110, 110))
        if not bad:
            d.line([(22, y + 8), (27, y + 13)], fill=(40, 40, 40), width=2)
            d.line([(27, y + 13), (34, y + 3)], fill=(40, 40, 40), width=2)
        d.text((rng.randrange(44, 52), y), it, fill=color, font=f)
        if bad:
            d.text((rng.randrange(150, 162), y), "异常", fill=color, font=f)
        y += rng.randrange(24, 30)
    return img


_RENDER.update({
    "bank-transfer": _bank_transfer, "bank-freeze": _bank_freeze, "bank-statement": _bank_statement,
    "mfg-alarm": _mfg_alarm, "mfg-gauge": _mfg_gauge, "mfg-checklist": _mfg_checklist,
})

