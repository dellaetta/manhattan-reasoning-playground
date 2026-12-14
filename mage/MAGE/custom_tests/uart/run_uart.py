"""
Run MAGE on the custom UART transmitter spec (custom_tests/uart/uart_spec.txt).

Run from anywhere, e.g. from the MAGE root:
    python custom_tests/uart/run_uart.py

Outputs (relative to this folder):
    output_<run_identifier>/custom_uart_tx/rtl.sv   <- generated Verilog
    output_<run_identifier>/custom_uart_tx/tb.sv    <- MAGE's own testbench
    output_<run_identifier>/record.json             <- pass/tokens/cost/time
    log_<run_identifier>/custom_uart_tx/            <- full agent logs
"""

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path

from mage.agent import TopAgent
from mage.gen_config import get_llm, set_exp_setting
from mage.log_utils import get_logger

logger = get_logger(__name__)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]  # .../MAGE

args_dict = {
    "provider": "anthropic",
    "model": "claude-haiku-4-5",
    "spec_path": str(THIS_DIR / "uart_spec.txt"),
    "task_id": "uart_tx",
    "run_identifier": "uart_mage",
    "n": 1,  # one run
    "temperature": 0.85,
    "top_p": 0.95,
    # Max output tokens per single LLM response (NOT a total budget).
    # Run 1 used 8192: an RTL-editor reply hit that limit mid-JSON and crashed the run.
    "max_token": 16384,
    # Total-usage limits: these are what actually control how many tokens a run uses.
    # MAGE defaults are rtl_max_candidates=20, sim_max_retry=4.
    "rtl_max_candidates": 5,
    "sim_max_retry": 4,
    "key_cfg_path": str(REPO_ROOT / "key.cfg"),
    # USD per token for cost reporting (Claude Haiku 4.5: $1 / $5 per 1M tokens).
    # MAGE's built-in cost table doesn't include this model.
    "in_cost_per_token": 1.0 / 1_000_000,
    "out_cost_per_token": 5.0 / 1_000_000,
}


def run_round(args: argparse.Namespace, llm) -> None:
    start_time = time.monotonic()
    spec = Path(args.spec_path).read_text()
    task_id = args.task_id

    output_dir = THIS_DIR / f"output_{args.run_identifier}"
    log_dir = THIS_DIR / f"log_{args.run_identifier}"

    agent = TopAgent(llm)
    agent.set_output_path(str(output_dir))
    agent.set_log_path(str(log_dir))
    agent.set_redirect_log(True)
    agent.rtl_max_candidates = args.rtl_max_candidates
    agent.sim_max_retry = args.sim_max_retry

    print(f"Current task: {task_id}")
    # No golden testbench / reference RTL: MAGE writes and judges with its own testbench.
    is_pass, rtl_code = agent.run(
        benchmark_type_name="custom",
        task_id=task_id,
        spec=spec,
        golden_tb_path=None,
        golden_rtl_blackbox_path=None,
    )
    run_time = timedelta(seconds=time.monotonic() - start_time)

    tokens = agent.token_counter.get_sum_count()
    cost = (
        tokens.in_token_cnt * args.in_cost_per_token
        + tokens.out_token_cnt * args.out_cost_per_token
    )

    print(f"{task_id}: passed MAGE's own testbench = {is_pass}")
    print(f"Took {run_time}")
    print(f"Tokens: input {tokens.in_token_cnt}, output {tokens.out_token_cnt}")
    print(f"Estimated cost: ${cost:.4f} USD")
    print(f"RTL: {output_dir}/custom_{task_id}/rtl.sv")

    record = {
        "task_id": task_id,
        "model": args.model,
        "is_pass_self_tb": is_pass,
        "in_tokens": tokens.in_token_cnt,
        "out_tokens": tokens.out_token_cnt,
        "est_cost_usd": round(cost, 4),
        "run_time": str(run_time),
        "settings": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_token": args.max_token,
            "rtl_max_candidates": args.rtl_max_candidates,
            "sim_max_retry": args.sim_max_retry,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "record.json", "w") as f:
        json.dump(record, f, indent=4)


def main():
    args = argparse.Namespace(**args_dict)

    llm = get_llm(
        model=args.model,
        cfg_path=args.key_cfg_path,
        max_token=args.max_token,
        provider=args.provider,
    )
    set_exp_setting(temperature=args.temperature, top_p=args.top_p)

    identifier_head = args.run_identifier
    for i in range(args.n):
        print(f"Round {i+1}/{args.n}")
        args.run_identifier = f"{identifier_head}_{i}"
        run_round(args, llm)


if __name__ == "__main__":
    main()
