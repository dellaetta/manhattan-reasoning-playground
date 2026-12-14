#!/usr/bin/env python3
"""
Benchmark the UART transmitter designs (uart_spec.txt) against each other.

For each design it runs:
  1. compile    iverilog -g2012 (does it build?)
  2. lint       verilator --lint-only -Wall (warning count and types)
  3. structure  are tx / tx_busy / tx_done driven straight from flip-flops,
                as the spec's "registered outputs" asks? (text heuristic)
  4. bench_tb   functional test vs. a cycle-accurate model of the spec,
                split by CLKS_PER_BIT (2,3,4,5,7,868), scenario, and signal
  5. golden_tb  the unchanged MAGE/custom_tests/uart/golden_tb.sv, as a cross-check
  6. cost       tokens / cost / time from MAGE's record.json, when there is one

Writes results/<timestamp>/{REPORT.md, results.json, results.csv, logs/}
and copies REPORT.md to results/latest_REPORT.md.

Usage:  python3 benchmark/run_benchmark.py
Add or remove designs in DESIGNS below.
"""

import csv
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UART = ROOT / "MAGE" / "custom_tests" / "uart"

DESIGNS = [
    {
        "name": "chatbot",
        "label": "Simple chatbot",
        "rtl": ROOT / "chatbot" / "uart.sv",
        "record": None,
    },
    {
        "name": "mage_run1",
        "label": "MAGE run 1 (unmodified)",
        "rtl": UART / "runs/run1_unmodified/output_uart_mage_0/custom_uart_tx/rtl.sv",
        "record": UART / "runs/run1_unmodified/output_uart_mage_0/record.json",
    },
    {
        "name": "mage_run2",
        "label": "MAGE run 2 (editor fix)",
        "rtl": UART / "runs/run2_editor_fix/output_uart_mage_0/custom_uart_tx/rtl.sv",
        "record": UART / "runs/run2_editor_fix/output_uart_mage_0/record.json",
    },
]

BENCH_TB = HERE / "bench_tb.sv"
GOLDEN_TB = UART / "golden_tb.sv"
OUTPUTS = ("tx", "tx_busy", "tx_done")
SIM_TIMEOUT = 600


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=SIM_TIMEOUT)
    return p.returncode, p.stdout + p.stderr


# ---------------------------------------------------------------- structure
def always_blocks(src):
    """Yield (sensitivity, body) for each always block, matching begin/end nesting."""
    src = re.sub(r"//.*", "", src)
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    for m in re.finditer(r"\b(always_ff|always_comb|always_latch|always)\b\s*(@\s*\(([^)]*)\)|@\*)?", src):
        kind, sens = m.group(1), (m.group(3) or "*").strip()
        if kind == "always_comb":
            sens = "*"
        rest = src[m.end():]
        tokens = re.finditer(r"\bbegin\b|\bend\b|;", rest)
        depth, end = 0, None
        for t in tokens:
            if t.group() == "begin":
                depth += 1
            elif t.group() == "end":
                depth -= 1
                if depth == 0:
                    end = t.end(); break
            elif t.group() == ";" and depth == 0:
                end = t.end(); break
        yield sens, rest[:end] if end else rest


def output_drivers(path):
    src = path.read_text()
    result = {}
    for out in OUTPUTS:
        kinds = set()
        if re.search(rf"\bassign\s+{out}\b", src):
            kinds.add("assign (combinational)")
        for sens, body in always_blocks(src):
            if re.search(rf"(?<![\w.]){out}\s*(<=|=)(?!=)", body):
                kinds.add("flip-flop" if "posedge" in sens else "combinational always")
        result[out] = sorted(kinds) or ["not found"]
    registered = all(v == ["flip-flop"] for v in result.values())
    return registered, result


# ---------------------------------------------------------------- lint
def lint(path, logdir):
    code, out = run(["verilator", "--lint-only", "-Wall", "--top-module", "TopModule", str(path)], HERE)
    (logdir / "lint.log").write_text(out)
    kinds = {}
    for m in re.finditer(r"%(Warning|Error)-([A-Z0-9_]+)", out):
        key = f"{m.group(1)[0]}-{m.group(2)}"
        kinds[key] = kinds.get(key, 0) + 1
    n_err = sum(v for k, v in kinds.items() if k.startswith("E-"))
    return {"warnings": sum(kinds.values()) - n_err, "errors": n_err, "types": kinds}


# ---------------------------------------------------------------- simulation
def simulate_bench(path, logdir):
    exe = logdir / "bench.vvp"
    code, out = run(["iverilog", "-g2012", "-s", "tb", "-o", str(exe), str(BENCH_TB), str(path)], HERE)
    (logdir / "compile.log").write_text(out)
    if code != 0:
        return {"compiled": False}
    code, out = run(["vvp", "-n", str(exe)], logdir)
    (logdir / "bench_sim.log").write_text(out)
    exe.unlink(missing_ok=True)

    phases = {int(m[1]): m[2] for m in re.finditer(r"^PHASE (\d+) (\S+)", out, re.M)}
    rows = []
    for m in re.finditer(r"^BENCH (.*)$", out, re.M):
        d = {k: int(v) for k, v in (kv.split("=") for kv in m.group(1).split())}
        d["phase_name"] = phases.get(d["phase"], str(d["phase"]))
        rows.append(d)
    return {"compiled": True, "finished": "BENCH_DONE" in out, "rows": rows, "phases": phases}


def simulate_golden(path, logdir):
    exe = logdir / "golden.vvp"
    code, out = run(["iverilog", "-g2012", "-s", "tb", "-o", str(exe), str(GOLDEN_TB), str(path)], HERE)
    if code != 0:
        return {"compiled": False}
    code, out = run(["vvp", "-n", str(exe)], logdir)
    (logdir / "golden_sim.log").write_text(out)
    exe.unlink(missing_ok=True)
    m = re.search(r"errors: (.*)", out)
    errs = {int(k): int(v) for k, v in re.findall(r"C=(\d+):(\d+)", m.group(1))} if m else {}
    return {"compiled": True, "passed": "GOLDEN TB PASSED" in out, "errors": errs}


def summarize(bench):
    """Roll up bench rows into per-C, per-phase and per-signal totals."""
    rows = bench.get("rows", [])
    by_c, by_phase = {}, {}
    sig = {"tx": 0, "busy": 0, "done": 0, "glitch": 0}
    for r in rows:
        for key, table in ((r["C"], by_c), (r["phase_name"], by_phase)):
            t = table.setdefault(key, {"cycles": 0, "bad": 0})
            t["cycles"] += r["cycles"]; t["bad"] += r["bad"] + r["glitch"]
        for s in sig:
            sig[s] += r[s]
    cycles = sum(r["cycles"] for r in rows)
    bad = sum(r["bad"] for r in rows)
    glitch = sig["glitch"]
    return {
        "cycles": cycles,
        "bad_cycles": bad,
        "glitches": glitch,
        "cycle_accuracy": 1 - bad / cycles if cycles else 0.0,
        "passed": bench.get("finished", False) and bad == 0 and glitch == 0,
        "by_C": by_c,
        "by_phase": by_phase,
        "by_signal": sig,
        "scenarios_passed": sum(1 for v in by_phase.values() if v["bad"] == 0),
        "scenarios_total": len(by_phase),
    }


# ---------------------------------------------------------------- report
def pct(x):
    return f"{100 * x:.2f}%"


def cell(t):
    return "PASS" if t["bad"] == 0 else f"{t['bad']} ({pct(t['bad'] / t['cycles'])})"


def write_report(results, outdir):
    names = [r["label"] for r in results]
    head = "| | " + " | ".join(names) + " |\n|---|" + "---|" * len(names) + "\n"
    L = [f"# UART transmitter benchmark\n",
         f"Run: {datetime.now():%Y-%m-%d %H:%M}. Spec: `MAGE/custom_tests/uart/uart_spec.txt`.\n",
         "Designs:\n"]
    L += [f"- **{r['label']}**: `{Path(r['rtl']).relative_to(ROOT)}`" for r in results]
    L.append("\n## Summary\n")
    L.append(head.rstrip("\n"))

    def row(title, f):
        L.append(f"| {title} | " + " | ".join(f(r) for r in results) + " |")

    row("**Overall (bench_tb)**", lambda r: "**PASS**" if r["summary"]["passed"] else "**FAIL**")
    row("Cycle accuracy", lambda r: pct(r["summary"]["cycle_accuracy"]))
    row("Scenarios passed", lambda r: f"{r['summary']['scenarios_passed']} / {r['summary']['scenarios_total']}")
    row("Wrong cycles / checked", lambda r: f"{r['summary']['bad_cycles']:,} / {r['summary']['cycles']:,}")
    row("Golden TB (C=2..7)", lambda r: "PASS" if r["golden"].get("passed") else
        f"FAIL ({sum(r['golden'].get('errors', {}).values()):,} errors)")
    row("Works at default C=868", lambda r: "yes" if r["summary"]["by_C"].get(868, {"bad": 1})["bad"] == 0 else "no")
    row("Outputs driven by flip-flops", lambda r: "yes" if r["registered"] else "no")
    row("Verilator -Wall warnings", lambda r: str(r["lint"]["warnings"]) + (f" + {r['lint']['errors']} errors" if r["lint"]["errors"] else ""))
    row("MAGE passed its own TB", lambda r: "n/a" if not r["record"] else str(r["record"].get("is_pass_self_tb")))
    row("Tokens in / out", lambda r: "n/a" if not r["record"] else f"{r['record']['in_tokens']:,} / {r['record']['out_tokens']:,}")
    row("Est. cost (USD)", lambda r: "n/a" if not r["record"] else f"${r['record']['est_cost_usd']:.2f}")
    row("Run time", lambda r: "n/a" if not r["record"] else r["record"]["run_time"].split(".")[0])

    L.append("\n## Wrong cycles by scenario\n")
    L.append("Each scenario starts with a reset, so errors don't carry over. Totals over all CLKS_PER_BIT values; "
             "`PASS` = no wrong cycle and no output change away from a rising edge. "
             "Percentages are diluted by C=868, which runs far more cycles per frame than the small values, "
             "so a bug that hits every frame can still show as well under 1%. Use the counts and PASS/FAIL "
             "to compare designs, not the percentages.\n")
    L.append(head.rstrip("\n"))
    for ph in results[0]["bench"].get("phases", {}).values():
        row(f"`{ph}`", lambda r, ph=ph: cell(r["summary"]["by_phase"].get(ph, {"bad": 0, "cycles": 1})))

    L.append("\n## Wrong cycles by CLKS_PER_BIT\n")
    L.append(head.rstrip("\n"))
    for c in sorted(results[0]["summary"]["by_C"]):
        row(f"C={c}", lambda r, c=c: cell(r["summary"]["by_C"].get(c, {"bad": 0, "cycles": 1})))

    L.append("\n## Mismatches by output signal\n")
    L.append("A cycle can be wrong on more than one signal.\n")
    L.append(head.rstrip("\n"))
    for s, title in (("tx", "`tx`"), ("busy", "`tx_busy`"), ("done", "`tx_done`"),
                     ("glitch", "changes away from a rising edge")):
        row(title, lambda r, s=s: f"{r['summary']['by_signal'][s]:,}")

    L.append("\n## How each output is driven\n")
    L.append("The spec says tx, tx_busy and tx_done are registered. This is a text check of the RTL, "
             "not synthesis: \"combinational\" means the output is computed from registered state. "
             "That can still behave correctly in simulation, but it doesn't follow the spec's wording.\n")
    L.append(head.rstrip("\n"))
    for o in OUTPUTS:
        row(f"`{o}`", lambda r, o=o: ", ".join(r["drivers"][o]))

    L.append("\n## Lint warnings by type\n")
    kinds = sorted({k for r in results for k in r["lint"]["types"]})
    if kinds:
        L.append(head.rstrip("\n"))
        for k in kinds:
            row(f"`{k}`", lambda r, k=k: str(r["lint"]["types"].get(k, 0)))
    else:
        L.append("No warnings.")

    L.append("\n## First mismatches\n")
    for r in results:
        log = (outdir / "logs" / r["name"] / "bench_sim.log")
        lines = [l for l in log.read_text().splitlines() if "MISMATCH" in l][:5] if log.exists() else []
        L.append(f"**{r['label']}**\n")
        L.append("```\n" + ("\n".join(lines) if lines else "(none)") + "\n```\n")

    L.append("## Files\n")
    L.append("- `results.json`, `results.csv`: all numbers in this report")
    L.append("- `logs/<design>/`: compile, lint and simulation output")
    L.append("- Testbench: `benchmark/bench_tb.sv`. Re-run: `python3 benchmark/run_benchmark.py`")
    (outdir / "REPORT.md").write_text("\n".join(L) + "\n")


def main():
    outdir = HERE / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    results = []
    for d in DESIGNS:
        print(f"== {d['label']}")
        logdir = outdir / "logs" / d["name"]
        logdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(d["rtl"], logdir / "rtl.sv")

        registered, drivers = output_drivers(d["rtl"])
        bench = simulate_bench(d["rtl"], logdir)
        r = {
            "name": d["name"], "label": d["label"], "rtl": str(d["rtl"].relative_to(ROOT)),
            "record": json.loads(d["record"].read_text()) if d["record"] and d["record"].exists() else None,
            "lint": lint(d["rtl"], logdir),
            "registered": registered, "drivers": drivers,
            "bench": bench, "summary": summarize(bench),
            "golden": simulate_golden(d["rtl"], logdir),
        }
        s = r["summary"]
        print(f"   bench: {'PASS' if s['passed'] else 'FAIL'}  accuracy {pct(s['cycle_accuracy'])}  "
              f"scenarios {s['scenarios_passed']}/{s['scenarios_total']}  "
              f"golden: {'PASS' if r['golden'].get('passed') else 'FAIL'}")
        results.append(r)

    (outdir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    with open(outdir / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design", "C", "phase", "cycles", "bad", "tx", "busy", "done", "glitch", "first_bad_ns"])
        for r in results:
            for row in r["bench"].get("rows", []):
                w.writerow([r["name"], row["C"], row["phase_name"], row["cycles"], row["bad"],
                            row["tx"], row["busy"], row["done"], row["glitch"], row["first_bad"]])
    write_report(results, outdir)
    shutil.copy(outdir / "REPORT.md", HERE / "results" / "latest_REPORT.md")
    print(f"\nReport: {outdir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
