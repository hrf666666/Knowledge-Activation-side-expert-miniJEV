"""Quality gates for generated distillation cases."""
from __future__ import annotations
import math,re
from collections import Counter

def is_usable_text(text: str) -> bool:
    s=re.sub(r"\s+","",str(text or ""))
    if len(s)<15:return False
    if len(set(s))<=3:return False
    if re.search(r"(.)\1{7,}",s):return False
    for n in range(2,13):
        if any(len(m.group(0))/len(s) > 0.55 for m in re.finditer(rf"(.{{{n}}})\1{{3,}}",s)):
            return False
    informative=sum(ch.isalnum() or "\u4e00"<=ch<="\u9fff" for ch in s)
    if informative/max(len(s),1)<0.25:return False
    if len(Counter(s).most_common(1)) and Counter(s).most_common(1)[0][1]/len(s)>0.65:return False
    return True

def filter_cases(cases, options):
    groups={};stats=Counter();labels=Counter()
    for c in cases:
        state=str(c.get("state", "")); key=state.strip()
        if not is_usable_text(state): stats["invalid_text"]+=1;continue
        t=c.get("teacher") or {}; lab=t.get("label");w=t.get("weight")
        local_opts=c.get("options") or options
        if not isinstance(lab,int) or not 0<=lab<len(local_opts) or local_opts[lab] not in options or not isinstance(w,(int,float)) or not math.isfinite(float(w)) or float(w)<=0:
            stats["invalid_teacher"]+=1;continue
        canonical=options.index(local_opts[lab])
        groups.setdefault(key,[]).append((canonical,c))
    out=[]
    for key,items in groups.items():
        labs={x[0] for x in items}
        if len(labs)>1:
            stats["conflicting_duplicates"]+=len(items);continue
        if len(items)>1:stats["duplicates"]+=len(items)-1
        label,c=items[0];out.append(c);labels[options[label]]+=1
    stats["labels"]=dict(labels)
    return out,dict(stats)
