"""Generate a standalone HTML viewer and a separate CPU-only workbook."""
import base64
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys

import numpy as np
import xlsxwriter


def read(bundle, name):
    with (bundle/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def windows(bundle):
    raw = read(bundle,"windows")
    rows = []
    for phase in ["startup","steady"]:
        for n in [1,4,8,16]:
            for k in [1,2,3]:
                group = [r for r in raw if r["phase"]==phase and int(r["n"])==n and int(r["sweeps"])==k]
                serial, batch = [median(float(r[key]) for r in group) for key in ["serial_s","batch_s"]]
                rows.append(dict(phase=phase,windows=n,sweeps=k,serial_s=serial,
                                 batch_s=batch,ceiling=serial/batch))
    return rows


def register(bundle):
    notes = {
        "B00": "Two-pass double-precision D2Q9 CPU comparator",
        "B02": "Fresh process, 400–500 and 2000–2100. See Restart.",
        "K01": "Fuse collision and streaming",
        "K03": "Use direct streaming offsets for interior sites",
        "P01": "FP32 populations with FP64 arithmetic",
        "K08": "Directly time K01 with P01",
        "W01": "Check exact starts, diagnostics, frames and final populations",
        "W02": "OpenMP batches. See Windows.",
        "L08": "Output regression using three training widths, no time integration",
        "Z01": "Fixed methods across nominal and two held-out widths",
        "I00": "Explicit model has no linear solve",
    }
    plan = (bundle/"Freezi_GPU_Test_Plan.md").read_text()
    rows = []
    for line in plan.splitlines():
        if not re.match(r"^\| [A-Z]\d\d ",line):
            continue
        code, control, change, _ = line.strip("|").strip().split(" | ")
        reason = {
            "A":"No GPU launches or host-to-device transfers",
            "I":"No implicit system in this model",
            "G":"Single uniform 2D grid with a prescribed paddle",
            "W":"No causal prediction or Parareal correction in this pilot",
            "K":"No moment encoding or temporal tiling in this pilot",
            "P":"No quantization or mixed spatial precision bands",
            "L":"Only a linear predictor of saved outputs is implemented",
            "B":"No grid refinement or independent physical reference",
            "C":"No independent classical finalist rerun",
            "Z":"No production profile or finalist ablations",
        }[code[0]]
        status = "Mock only" if code in notes else ("N/A" if code[0] in "AI" else "Untested")
        rows.append(dict(ID=code,scope=status,description=notes.get(code,reason),original_test=change))
    return rows


def decide(results, ranks):
    order = {r["method"]:r["order"] for r in ranks}
    rows = []
    for mode in ["cold","reuse"]:
        group = [r for r in results if r["mode"]==mode]
        def eligible(method):
            return order[method]=="pass" and all(r["accuracy"]=="pass" for r in group if r["method"]==method)
        nominal = [r for r in group if r["case"]=="nominal" and eligible(r["method"])]
        for category in ["classical","all"]:
            options = [r for r in nominal if category=="all" or r["method"]!="L08"]
            if not options:
                continue
            best = min(options,key=lambda r:float(r["seconds"]))
            worst = max(float(r["ratio_high"]) for r in group if r["method"]==best["method"])
            rows.append(dict(mode=mode,category=category,method=best["method"],
                             nominal_speedup=float(best["speedup"]),worst_upper_ratio=worst,
                             threshold=next((f"{t}×" for t in (20,10,5) if worst<=1/t),"below 5×")))
    return rows


def workbook(bundle, tables):
    with xlsxwriter.Workbook(bundle/"Mock_Experiments.xlsx") as book:
        top = book.add_format(dict(bg_color="#0A3746",font_color="white",bold=True,font_size=14,indent=1,valign="vcenter"))
        header = book.add_format(dict(bg_color="#146B68",font_color="white",bold=True,valign="vcenter"))
        note = book.add_format(dict(bg_color="#E5F2F3",font_color="#184056",text_wrap=True,valign="vcenter",indent=1))
        styles = {}
        for i in range(2):
            for kind,form in [("text","General"),("int","0"),("float","0.0000"),("small","0.00E+00")]:
                styles[i,kind] = book.add_format(dict(bg_color=["#FFFFFF","#EFF6F7"][i],font_color="#173646",
                    num_format=form,text_wrap=True,valign="vcenter"))
        for title, desc, rows in tables:
            sheet = book.add_worksheet(title)
            sheet.hide_gridlines(2)
            keys = list(rows[0])
            widths = [min(55,max(13,len(k)+4,max(len(str(r[k])) for r in rows)+2)) for k in keys]
            if title=="Summary":
                widths=[max(19,w) for w in widths]
            for col,width in enumerate(widths):
                sheet.set_column(col,col,width)
            span = min(len(keys)-1,6)
            sheet.merge_range(0,0,0,span,"FREEZI   /   CPU mock   /   "+title,top)
            sheet.merge_range(1,0,1,span,desc,note)
            sheet.set_row(0,35)
            sheet.set_row(1,58)
            sheet.set_row(3,24)
            sheet.write_row(3,0,keys,header)
            sheet.freeze_panes(4,1)
            sheet.autofilter(3,0,len(rows)+3,len(keys)-1)
            for i,row in enumerate(rows):
                sheet.set_row(i+4,85 if title=="Register" else 62 if title=="Trials" else 42)
                for col,key in enumerate(keys):
                    value = row[key]
                    kind = "text"
                    try:
                        if key.endswith("sha256"):
                            raise ValueError()
                        value = float(value)
                        kind = "int" if value.is_integer() else ("small" if abs(value)<0.001 else "float")
                    except ValueError:
                        pass
                    sheet.write(i+4,col,value,styles[i%2,kind])


def generate(bundle):
    p = json.loads((bundle/"plan.json").read_text())
    env = json.loads((bundle/"environment.json").read_text())
    results, ranks = read(bundle,"results"),read(bundle,"ranking")
    w = windows(bundle)
    decisions = decide(results,ranks)
    limits = [dict(metric=k,maximum=v,unit="fraction") for k,v in p["limits"].items()]
    workbook(bundle,[
        ("Summary","Synthetic CPU demonstration only. Fastest nominal median meeting mock limits and holdout order. Threshold uses the worst upper paired time ratio over three cases. L08 only predicts recorded outputs.",decisions or [dict(mode="none",category="unresolved",method="none",threshold="unresolved")]),
        ("Results","Median wall seconds and speedups versus B00 and direct parent. Intervals are paired time ratios. Accuracy is relative to a same-grid proxy. No GPU measurements.",results),
        ("Limits","Dimensionless numerical checks against B00. The ranking margin is {:.0%}. No thermal model, grid convergence or physical certification.".format(p["meaningful_torque_difference"]),limits),
        ("Ranking","Lower mean steady torque wins for this exercise. Delta is wide divided by narrow minus one.",ranks),
        ("Windows",f"Optimistic known-start ceiling for {env['windows_command'][9]}. Serial seconds divided by total seconds for all sweeps. No causal speedup claim.",w),
        ("Restart","Each row passed a byte comparison of 100 consecutive full states plus diagnostics and the final frame in a new process.",read(bundle,"restart")),
        ("Register","Original experiment IDs for traceability. Every entry here concerns the CPU demonstration only.",register(bundle)),
        ("Trials","Trial −1 is warm-up. Each measured block uses a shuffled method order. Commands run from the bundle directory.",read(bundle,"trials")),
    ])
    # Quantize speed for visualization only. Validation always uses the raw doubles.
    frames = {}
    for r in results:
        if r["mode"]!="cold":
            continue
        field = np.fromfile(bundle/r["output"])[2*p["steps"]:].reshape(-1,3)
        speed = np.linalg.norm(field[:,1:],axis=1)/p["tip_speed"]
        frames[r["output"]] = base64.b64encode(np.round(np.clip(speed,0,1)*255).astype("u1")).decode()
    data = dict(plan=p,results=results,ranking=ranks,windows=w,frames=frames,
                sequential=env["windows_command"][9],decisions=decisions)
    html = (bundle/"view.html").read_text().replace("/*DATA*/",json.dumps(data,separators=(",",":")))
    (bundle/"report.html").write_text(html)


if __name__=="__main__":
    generate(Path(sys.argv[1]))
