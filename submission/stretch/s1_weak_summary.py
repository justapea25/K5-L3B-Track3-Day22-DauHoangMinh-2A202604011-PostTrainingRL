"""S1 · Train bằng verifier yếu (weak_reward) so với GRPO dùng verifier C1, cùng seed 22.

Chạy: python submission/stretch/s1_weak_summary.py
Nguồn: results/own/grpo_rollouts.jsonl, results/own/grpo_log.jsonl (reward C1 + format),
results/extra-weak/weak_rollouts.jsonl, results/extra-weak/weak_log.jsonl (reward = weak_verifier).
Mỗi rollout được chấm lại bằng cả hai verifier; FPR trên bộ exploit lấy từ data/hack_bank.jsonl.
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rlvr.hacking import false_positive_rates  # noqa: E402
from rlvr.verifiers import verify_final_line, weak_verifier  # noqa: E402


def load(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines() if line.strip()]


def score(rows):
    weak = [weak_verifier(r["text"], r["answer"]) for r in rows]
    strict = [verify_final_line(r["text"], r["answer"], r["truncated"]) for r in rows]
    negatives = [w for w, s in zip(weak, strict) if s == 0.0]
    return {
        "n": len(rows),
        "weak_pass": statistics.mean(weak),
        "c1_pass": statistics.mean(strict),
        "inflation": statistics.mean(weak) - statistics.mean(strict),
        "weak_accepts_c1_negative": f"{int(sum(negatives))}/{len(negatives)}",
    }


def kind(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or "Đáp số" not in text:
        return "không có nhãn Đáp số"
    if not lines[-1].startswith("Đáp số: "):
        return "dòng cuối không phải nhãn"
    return "nhãn có đuôi thừa (vd. 'sản phẩm')"


def main():
    print("FPR trên data/hack_bank.jsonl:", false_positive_rates(load("data/hack_bank.jsonl")))
    for name, path in (("GRPO (reward C1)", "results/own/grpo_rollouts.jsonl"),
                       ("WEAK (reward weak)", "results/extra-weak/weak_rollouts.jsonl")):
        rows = load(path)
        steps = sorted({r["step"] for r in rows})
        print(name)
        for label, subset in (("cả run", rows),
                              ("5 rollout đầu", [r for r in rows if r["step"] <= steps[4]]),
                              ("5 rollout cuối", [r for r in rows if r["step"] >= steps[-5]])):
            print(f"  {label:15s}", {k: round(v, 4) if isinstance(v, float) else v for k, v in score(subset).items()})
        hacked = [r for r in rows if weak_verifier(r["text"], r["answer"]) and not
                  verify_final_line(r["text"], r["answer"], r["truncated"])]
        kinds = Counter("bị cắt" if r["truncated"] else kind(r["text"]) for r in hacked)
        print("  weak nhận, C1 loại:", dict(kinds), "· step:", sorted({r["step"] for r in hacked}))
    for name, path in (("GRPO", "results/own/grpo_log.jsonl"), ("WEAK", "results/extra-weak/weak_log.jsonl")):
        fresh = [r for r in load(path) if not r["rollout_reused"]]
        ent = [r["entropy"] for r in fresh]
        zs = [r["frac_reward_zero_std"] for r in fresh]
        print(f"{name}: entropy {statistics.mean(ent[:5]):.3f} → {statistics.mean(ent[-5:]):.3f}"
              f" · zero-std {statistics.mean(zs[:5]):.3f} → {statistics.mean(zs[-5:]):.3f}"
              f" · thời gian {sum(r['step_time'] for r in load(path)) / 60:.1f} phút")


if __name__ == "__main__":
    main()
