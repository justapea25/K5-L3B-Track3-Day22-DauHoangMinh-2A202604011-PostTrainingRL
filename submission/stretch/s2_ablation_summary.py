"""S2 · Tóm tắt ablation online_sampling (GRPO + Dynamic Sampling) so với GRPO gốc, cùng seed 22.

Chạy: python submission/stretch/s2_ablation_summary.py
Nguồn: results/own/grpo_log.jsonl (GRPO gốc), results/abl_online_sampling/{grpo_log.jsonl,manifest.json}.
"""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS_PER_BATCH = 4


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fresh(rows):
    return [r for r in rows if not r["rollout_reused"]]


def mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return statistics.mean(values) if values else float("nan")


def main():
    base = load(ROOT / "results/own/grpo_log.jsonl")
    abl = load(ROOT / "results/abl_online_sampling/grpo_log.jsonl")
    ds = json.loads((ROOT / "results/abl_online_sampling/manifest.json").read_text())["train"]["grpo"]["dynamic_sampling"]

    generated = sum(d["groups_generated"] for d in ds)
    kept = sum(len(d["kept"]) for d in ds)
    filled = sum(len(d["filled"]) for d in ds)
    batches = len(ds)
    print(f"Dynamic Sampling: {batches} batch x {GROUPS_PER_BATCH} nhóm = {batches * GROUPS_PER_BATCH} chỗ")
    print(f"  nhóm sinh ra            : {generated}")
    print(f"  nhóm có tín hiệu giữ lại: {kept}")
    print(f"  nhóm zero-std bị bỏ     : {generated - kept}")
    print(f"  trong đó dùng để bù     : {filled}  (batch hết vòng mà chưa đủ nhóm có tín hiệu)")
    print(f"  batch phải bù           : {sum(1 for d in ds if d['filled'])}; batch toàn bù: {sum(1 for d in ds if len(d['filled']) == GROUPS_PER_BATCH)}")
    print(f"  phân bố số vòng         : { {r: sum(1 for d in ds if d['rounds'] == r) for r in (1, 2, 3)} }")

    base_signal = sum((1 - r["frac_reward_zero_std"]) * GROUPS_PER_BATCH for r in fresh(base))
    print(f"GRPO gốc: nhóm có tín hiệu trong batch = {base_signal:.0f}/{len(fresh(base)) * GROUPS_PER_BATCH}")

    for name, rows in (("GRPO", base), ("GRPO+DS", abl)):
        f = fresh(rows)
        print(f"{name:8s} correctness đầu/cuối {mean(f[:5], 'correctness'):.3f}/{mean(f[-5:], 'correctness'):.3f}"
              f" · entropy {mean(f[:5], 'entropy'):.3f}/{mean(f[-5:], 'entropy'):.3f}"
              f" · thời gian {sum(r['step_time'] for r in rows) / 60:.1f} phút"
              f" · step sinh mới TB {mean(f, 'step_time'):.1f} s")


if __name__ == "__main__":
    main()
