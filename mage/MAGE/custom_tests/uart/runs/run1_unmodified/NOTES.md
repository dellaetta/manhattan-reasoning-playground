# Run 1: UART transmitter, MAGE before the crash fixes

Date: 2026-12-03 (run from 22:05 to 22:10)
Task: `uart_tx` (spec: `uart_spec.txt`)
Model: `claude-haiku-4-5` via the Anthropic API
MAGE base commit: see `analysis/mage_base_commit.txt`. Local changes to MAGE at the time are in `analysis/mage_code_changes.diff`:
- removed `temperature`/`top_p`/`top_k` from requests, because the current Anthropic API rejects them (`gen_config.py`)
- applied JSON clean-up to Claude replies too (`token_counter.py`)
- broader stripping of markdown fences and `<output_format>` tags (`utils.py`)

Settings (from `run_uart.py`): temperature 0.85 / top_p 0.95 (both removed before sending, see above),
max_token 8192 (per reply), rtl_max_candidates 5, sim_max_retry 4, no golden testbench given to MAGE.

## Terminal summary

```
uart_tx: passed MAGE's own testbench = False
Took 0:05:02.506339
Tokens: input 173568, output 43485
Estimated cost: $0.3910 USD
```

## What happened

1. MAGE wrote a testbench (`tb.sv`) and a first-draft RTL.
2. The judge blamed the testbench and rewrote it 3 times. Mismatches against the first draft: 160 → 36 → 6.
3. MAGE generated 5 new RTL candidates (some needed syntax-fix retries). Mismatches against its testbench: 12, 12, 14, 61, **2**.
4. It picked the candidate with 2 mismatches (the saved `output_uart_mage_0/custom_uart_tx/rtl.sv`) and passed it to the RTL editor.
5. **Crash:** in editor round 1 of 15, Haiku's reply hit the 8192-token limit partway through its `"reasoning"` string. The JSON was never closed (no `}`), so `json.loads` in `rtl_editor.py:347` (`parse_output`, which has no error handling) raised `JSONDecodeError`. `agent._run` caught it and recorded the task as failed. See `log_uart_mage_0/custom_uart_tx/mage_rtl.log` and the end of `mage.rtl_editor.log`.

## Findings

- **MAGE's own testbench is wrong.** It expects `tx_done` high for 2 cycles (`tb.sv` lines ~69–71 and ~179: `transmission_just_completed`), but the spec says exactly 1 cycle. Both remaining mismatches (t=440 and t=1440) come from this bug.
- **The final RTL is correct.** It passes the independent `golden_tb.sv` with 0 errors for CLKS_PER_BIT = 2, 3, 4, 5, 7 (`analysis/golden_tb_result_final_rtl.txt`).
- **Haiku's first draft (single-LLM baseline) is wrong.** It fails `golden_tb.sv` with 3,400–5,800 errors per CLKS_PER_BIT (`analysis/golden_tb_result_first_draft.txt`, `analysis/initial_rtl_first_draft.sv`, pulled out of `mage.agent.log`).
- So, on this run, best-of-5 candidate selection turned a wrong first draft into a correct design, even with an imperfect self-written testbench. The editor stage contributed nothing because it crashed, and there was nothing left for it to fix.
- Spec point not checked by simulation: the final RTL drives `tx`/`tx_busy`/`tx_done` from `always @(*)` logic over registered state rather than directly from flip-flops. It behaves the same (outputs only change on rising edges), but it doesn't match the spec's "registered outputs" wording.
- Causes: an output-length limit (config) combined with missing parse-error handling in MAGE's editor, plus a self-generated testbench error. The API calls themselves all succeeded (HTTP 200).

## Files

- `output_uart_mage_0/`: MAGE outputs (`rtl.sv`, `tb.sv`, `if.sv`, `record.json`)
- `log_uart_mage_0/`: full MAGE agent logs
- `uart_spec.txt`, `run_uart.py`, `golden_tb.sv`: inputs/scripts as used
- `analysis/`: first-draft RTL, test results, MAGE code diff, base commit

Re-check:
```
iverilog -g2012 -o sim golden_tb.sv output_uart_mage_0/custom_uart_tx/rtl.sv && vvp -n sim
```
