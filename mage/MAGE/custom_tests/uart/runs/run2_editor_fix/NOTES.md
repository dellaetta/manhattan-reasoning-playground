# Run 2: UART transmitter, after the editor crash fixes

Date: 2026-12-04 (run from 15:21 to 15:25)
Task: `uart_tx`, model `claude-haiku-4-5`, same spec as run 1.
Changes since run 1: `max_token` 8192 → 16384, and the RTL editor retries on a reply it can't parse
instead of crashing (`analysis/mage_code_changes.diff`). Other settings unchanged
(rtl_max_candidates 5, sim_max_retry 4, no golden testbench given to MAGE).

## Terminal results

```
uart_tx: passed MAGE's own testbench = False
Took 0:03:18.995375
Tokens: input 105344, output 22218
Estimated cost: $0.2164 USD
```

## What went wrong

MAGE ran out of testbench-fix attempts and stopped before it ever worked on the Verilog.

1. MAGE wrote a testbench and a first-draft RTL. Simulation: 38 mismatches.
2. On each failure the judge (`sim_judge`) decided the **testbench** was at fault, all 4 times, and MAGE rewrote it.
   Results: 38 mismatches → 0 (failed, tb errors) → 0 (failed, tb errors) → 7. The 4th rewrite was never simulated.
3. With all 4 attempts (`sim_max_retry`) used, MAGE hit `assert not tb_need_fix` (`src/mage/agent.py:130`)
   and the run ended (`log_uart_mage_0/custom_uart_tx/mage_rtl.log`).
4. Candidate generation and the RTL editor never ran (`mage.rtl_editor.log` is empty).
   The saved `rtl.sv` is Haiku's unchanged first draft.

The judge was at least partly wrong. The RTL has a real bug that MAGE's last testbench was catching
(see below), but the judge still blamed the testbench.

## How it differed from run 1

| | Run 1 | Run 2 |
|---|---|---|
| Where it stopped | Crash in RTL editor round 1 (reply cut off at 8192 tokens) | Assert after 4 testbench rewrites |
| Judge verdicts | Blamed tb 3 times, then RTL | Blamed tb all 4 times |
| Candidate generation (5 designs) | Ran; best had 2 mismatches | Never reached |
| Final `rtl.sv` | Best of 5 new candidates | First draft, unchanged |
| Passes golden_tb.sv | **Yes** (0 errors) | **No** (1,702–4,622 errors) |
| Time / tokens in / out / cost | 5:02 / 173,568 / 43,485 / $0.39 | 3:19 / 105,344 / 22,218 / $0.22 |

The run 1 crash fix wasn't tested this run, because the editor was never reached.
In both runs Haiku's first draft was wrong. Run 1 recovered only because it got to candidate generation.

## Does the Verilog pass our benchmark?

**No.** `golden_tb.sv` result (`analysis/golden_tb_result_final_rtl.txt`):

```
errors: C=2:4622 C=3:3459 C=4:2807 C=5:2307 C=7:1702
GOLDEN TB FAILED
```

Bug: off-by-one bit timing. The bit index is computed from a counter that starts one cycle late, so after
the start bit each frame bit appears one cycle off from its proper boundary (first error at cycle 5 when CLKS_PER_BIT=4).
Against MAGE's final (unsimulated) testbench it gets 3 mismatches (`analysis/mage_tb_result_final_rtl.txt`).

## Possible next step (not done)

Replace the assert at `agent.py:130` with a fallback: when testbench attempts run out, continue to
candidate generation with the latest testbench instead of quitting.

## Files

- `output_uart_mage_0/`, `log_uart_mage_0/`: MAGE outputs and full logs
- `uart_spec.txt`, `run_uart.py`, `golden_tb.sv`: inputs as used
- `analysis/`: golden and MAGE testbench results, MAGE code diff, base commit
