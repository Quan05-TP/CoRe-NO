"""Build a self-contained Chinese rank explorer from the released measurements."""
from pathlib import Path
import csv
import json
import sys

PANELS = {
    "Layer": "分层介质声波", "Gauss": "高斯介质声波",
    "Interior": "大规模多孔对流 · 内部", "Wall": "大规模多孔对流 · 近壁",
    "Center": "多孔对流 C · 中心", "Boundary": "多孔对流 C · 边界",
    "Movie1": "多孔对流 A · 早期", "Movie2": "多孔对流 A · 晚期",
    "Sound": "ISOBEL 四房间声场", "RawRoom": "单房间原始声场",
    "Plate": "实验板中导波", "Single0": "单源弹性波 · 分量 0",
    "Single1": "单源弹性波 · 分量 1", "Diffuse0": "弥散弹性波 · 分量 0",
    "Diffuse1": "弥散弹性波 · 分量 1", "Energy": "太阳对流 · 比内能",
    "Vertical": "太阳对流 · 垂向速度",
    "Inclusion": "声波 · 夹杂介质", "Interface": "声波 · 不连续界面",
    "Buoyant": "浮力驱动烟雾 · 密度", "LayerDNS": "自建热对流 · 温度",
}
ROOT = Path(__file__).resolve().parents[1]
STAGES = {50:"interior50", 51:"chrono51", 52:"parity52"}
REFERENCES = ("Dense Conv DeepONet Fourier Attention DirectMix Witness Concord "
              "GroupDeep OddDeep Vector Plain NoSign OrbitFlow Hold IDW Mean Near "
              "Plane Trace TraceJ0 Ridge Nystrom FullAKR DeltaAKR Marginal Deleted "
              "Conservative Folded SignedTrunk DeepWide").split()


def read():
    result = []
    for stage, folder in STAGES.items():
        with (ROOT / folder / "report" / "ranking.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                item = dict(stage=stage, label=PANELS[row["panel"]])
                for k, v in row.items():
                    if k in ("archive", "panel", "method", "best", "second", "pool", "clock"):
                        item[k] = v
                    elif v:
                        item[k] = float(v) if any(t in v for t in ".eE") else int(v)
                    else:
                        item[k] = None
                result.append(item)
    assert len(result) == 630
    return sorted(result, key=lambda r:list(PANELS).index(r["panel"]))


def named_comparisons():
    """Keep each H50 reference fixed across all panels and both clocks."""
    rows = []
    assert len(set(REFERENCES)) == len(REFERENCES) == 31
    for stage in (50, 52):
        base = ROOT / STAGES[stage] / "report"
        with (base / "ranking.csv").open(encoding="utf8") as f:
            panels = [(r["archive"], r["panel"]) for r in csv.DictReader(f)
                      if (r["delay"], r["clock"], r["pool"]) == ("0", "time", "same")]
        for archive, panel in panels:
            with (base / archive / "pairs.csv").open(encoding="utf8") as f:
                items = {(r["clock"], r["method"]): r for r in csv.DictReader(f)
                         if r["panel"] == panel and r["delay"] == "0" and r["layout"] == "Cross"}
            for name in REFERENCES:
                time, fixed = items["time", name], items["fixed", name]
                rows.append(dict(stage=stage, panel=panel, label=PANELS[panel], method=name,
                                 time=float(time["gain"]), fixed=float(fixed["gain"]),
                                 replicated=bool(time["lo"] and fixed["lo"]),
                                 passed=int(time["passClock"]) * int(fixed["passClock"])))
    assert len(rows) == 21 * 31
    return sorted(rows, key=lambda r:list(PANELS).index(r["panel"]))


def build(path):
    page = (Path(__file__).with_name("review.html")).read_text(encoding="utf8")
    assert page.count("<!--INSERT-->") == 1
    data = json.dumps(read(), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert "<" not in data
    path.parent.mkdir(parents=True, exist_ok=True)
    named = json.dumps(named_comparisons(), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert "<" not in named and page.count("<!--NAMED-->") == 1
    path.write_text(page.replace("<!--INSERT-->", data).replace("<!--NAMED-->", named), encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
