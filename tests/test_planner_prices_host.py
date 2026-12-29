#!/usr/bin/env python3
"""Source scan: which price of a long conversation each line of the decode step reads.

StaticSpecCostTable has two curves. plan_kv_us() and plan_cost_us() hold the measured prices and are only for the choice of
the drafts of one request, at the length of its history. What a request learns from its steps (observe_narrow, the fork step),
and the choice of the steps the timing model learns from, stay with the older floor_us(), step_ms() and renewal_cost_us().
The scan ignores comments and white space, and tries itself on lines turned the wrong way.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEP = "src/engine/12_step_tp4.cuh"

# Every call of a planner price in src and what it is given.
PLANNER = sorted([
    "r0_c1.spec_state.static_cost.plan_kv_us(r0_c1.next_pos)",
    "constautoprices=static_cost.plan_cost_us(dec_slots[0].base_pos,fork_cont_row_ms_eff);",
    "tree_v2_kv_delta_us=static_cost.plan_kv_us(dec_slots[0].base_pos);",
] + ["tree_v2_kv_delta_us=st_cost.plan_kv_us(dec_slots[0].base_pos);"] * 3)
# What must stay with the older price, and how often it is there.
OLDER = {
    "autonarrow_step_ms=[&]()->double{if(!binv_exact)returnest_step_ms_narrow;": 1,
    "returncost.step_ms(sds.rows(),0,sds.base_pos);};": 1,
    "constautoprices=cost.renewal_cost_us(primary.base_pos,": 1,
    "prices.floor_us(dec_slots[0].base_pos)==prices.floor_us(0)": 1,
    ".observe_narrow(emitted,narrow_step_ms());": 2,
    ".observe_narrow(": 2,
}


def bare(code):
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", " ", code, flags=re.S))


def faults(step, others=""):
    step, others = bare(step), bare(others)
    lines = [m.group(0) for m in re.finditer(r"[^;{}]*\bplan_(?:kv|cost)_us\([^;]*;", step)]
    calls = [next((p for p in PLANNER if p in line), line) for line in lines]
    out = [] if sorted(calls) == PLANNER else [f"planner prices are read as {sorted(set(calls)) or 'nothing'}, {len(calls)} times"]
    if re.search(r"plan_(?:kv|cost)_us\(|\.observe_narrow\(", others):
        out.append("a second file reads the planner prices or feeds the copy policy")
    return out + [f"`{code}`: expected {want}, found {got}" for code, want in OLDER.items() if (got := step.count(code)) != want]


def main():
    step = (ROOT / STEP).read_text(encoding="utf-8")
    others = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "src").rglob("*.cu*")) if p != ROOT / STEP)
    found = faults(step, others)
    assert not found, "\n".join(found)
    for old, new in (
        ("static_cost.plan_cost_us(dec_slots[0].base_pos,", "static_cost.plan_cost_us(0,"),
        ("static_cost.plan_cost_us(", "static_cost.renewal_cost_us("),
        ("static_cost.plan_kv_us(r0_c1.next_pos)", "static_cost.plan_kv_us(0)"),
        ("st_cost.plan_kv_us(dec_slots[0].base_pos)", "st_cost.plan_kv_us(0)"),
        ("observe_narrow(emitted, narrow_step_ms())", "observe_narrow(emitted, est_step_ms_narrow)"),
        ("return cost.step_ms(sds.rows(), 0, sds.base_pos);", "return cost.plan_cost_us(sds.base_pos, 1.0).step_us(sds.rows(), 0, 0) / 1000.0;"),
        ("cost.renewal_cost_us(primary.base_pos,", "cost.plan_cost_us(primary.base_pos,"),
        ("prices.floor_us(dec_slots[0].base_pos) == prices.floor_us(0)", "prices.plan_kv_us(dec_slots[0].base_pos) == 0"),
    ):
        at = [m.start() for m in re.finditer(re.escape(old), step)]
        assert at, f"`{old}` is gone, repair the cases of this test"
        for i in at:
            assert faults(step[:i] + new + step[i + len(old):]), f"not noticed: `{old}` -> `{new}`"
    assert faults(step, "r.wide_copy_policy.observe_narrow(1, 2.0);")
    assert not faults(step.replace("cost.step_ms(sds.rows(), 0,", "cost.step_ms( sds.rows() ,\n  0, // rows\n"))
    print("[ALL PASS] test_planner_prices_host")


if __name__ == "__main__":
    main()
