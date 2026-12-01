"""Input contract shared by the native desktop planner and the portable engine."""
SCAFFOLDS = ("T33-16.1", "T33-17.1")
MODES = {"sequence": "CPU · 序列设计", "agent": "GPU · Agent 闭环", "rule": "GPU · 规则反馈", "fixed": "GPU · 固定策略"}


def validate(plan):
    if plan.get("mode") not in MODES or plan.get("scaffold") not in SCAFFOLDS:
        raise ValueError("请选择内置 T33 骨架和设计模式")
    for key, low, high in (("rounds",1,8),("generated",1,32),("predicted",0,8),("seed",1,2100)):
        if type(plan.get(key)) is not int or not low <= plan[key] <= high:
            raise ValueError(f"参数超出范围：{key} ({low}–{high})")
    if plan["mode"] == "sequence":
        if plan["rounds"] != 1 or plan["predicted"] != 0:
            raise ValueError("CPU 序列设计只生成一轮序列")
    elif not 1 <= plan["predicted"] <= plan["generated"]:
        raise ValueError("每轮预测数应在 1 和该轮生成数之间")
    if not isinstance(plan.get("title"), str) or not 1 <= len(plan["title"].strip()) <= 64:
        raise ValueError("请输入 1–64 个字的设计名称")
    return dict(plan)
