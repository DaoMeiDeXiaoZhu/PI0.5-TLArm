#!/usr/bin/env python
"""Real-robot A/B evaluation of a candidate against the champion from recorded episodes (or plain numbers), with a decision rule that cannot
be fooled by a lucky streak in 10-20 episodes.

    ab_eval.py schedule --n 10 --seed 1                                   # randomised, balanced A/B order for the operator
    ab_eval.py analyze --episodes-dir ARCHIVE --champion v000 --candidate v001 [--registry R --version v001]
    ab_eval.py analyze --counts 18/20 15/20                                # champion 18 of 20 succeeded, candidate 15 of 20 (no files needed)

Episodes come from the learner's archive (rl/archive/*.npz); `meta.policy_version` says which model produced each one (bridge --rl-policy-version),
`meta.outcome` is success|failure|timeout (unlabeled are ignored), `is_intervention` marks human takeover steps, `t` gives the duration.
A "success" is an episode with outcome success; failure and timeout both count as not-success. Episodes with human intervention are reported
separately and still count by their outcome (the operator decides beforehand whether interventions are allowed in an evaluation block).

Statistics: Beta(1,1) priors on both success rates, Monte-Carlo posterior of  d = p_candidate - p_champion.
  REJECT    if  P(d < -margin)  >= --reject-prob   (default 0.80, margin 0.10)   - evidence the candidate is WORSE by more than the margin
  PROMOTE   if  P(d > -margin)  >= --promote-prob  (default 0.90)  AND both arms have >= --min-episodes  AND time/intervention checks pass
  CONTINUE  otherwise (not enough evidence: collect more, do not decide yet).  IMPROVED is reported when P(d > 0) >= 0.90.
Guard rails on top: median time-to-success of the candidate must not be worse than +--time-tol (20 %) of the champion's (bootstrap P > 0.5 blocks),
and the intervention rate must not be worse than +--interv-tol (0.15 absolute) with posterior probability > 0.8.
Early stop: --stop-consecutive K consecutive candidate failures -> STOP (tell the operator to take the candidate off the robot now).
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(12345)


def schedule(n: int, seed: int) -> list[str]:
    """Balanced blocks of 2 (each block contains A once and B once, order random): no arm ever leads by more than one episode."""
    rnd = random.Random(seed); out = []
    for _ in range(n):
        blk = ["champion", "candidate"]; rnd.shuffle(blk); out += blk
    return out


def beta_diff(s_c: int, n_c: int, s_b: int, n_b: int, draws: int = 200_000) -> np.ndarray:
    pc = RNG.beta(1 + s_c, 1 + n_c - s_c, draws); pb = RNG.beta(1 + s_b, 1 + n_b - s_b, draws)
    return pc - pb


def decide(champ: dict, cand: dict, margin: float, promote_prob: float, reject_prob: float, min_episodes: int, time_tol: float,
           interv_tol: float, stop_consecutive: int) -> dict:
    n_b, s_b, n_c, s_c = champ["n"], champ["successes"], cand["n"], cand["successes"]
    out = dict(champion=dict(n=n_b, successes=s_b, rate=s_b / n_b if n_b else None), candidate=dict(n=n_c, successes=s_c, rate=s_c / n_c if n_c else None))
    if n_b == 0 or n_c == 0:
        out.update(decision="CONTINUE", reasons=["one arm has no episodes yet"]); return out
    d = beta_diff(s_c, n_c, s_b, n_b)
    p_worse, p_noninf, p_better = float((d < -margin).mean()), float((d > -margin).mean()), float((d > 0).mean())
    out.update(p_worse_than_margin=round(p_worse, 3), p_non_inferior=round(p_noninf, 3), p_better=round(p_better, 3), margin=margin,
               diff_mean=round(float(d.mean()), 3), diff_ci95=[round(float(np.quantile(d, .025)), 3), round(float(np.quantile(d, .975)), 3)])
    reasons, blocked = [], []
    tail = cand.get("outcomes", [])[-stop_consecutive:]
    if stop_consecutive and len(tail) == stop_consecutive and all(o != "success" for o in tail):
        out.update(decision="STOP", reasons=[f"{stop_consecutive} consecutive candidate failures: take the candidate off the robot"]); return out
    # time to success
    tb, tc = np.array(champ.get("success_times", [])), np.array(cand.get("success_times", []))
    if len(tb) >= 3 and len(tc) >= 3:
        boot = np.array([np.median(RNG.choice(tc, len(tc))) / np.median(RNG.choice(tb, len(tb))) - 1 for _ in range(4000)])
        p_slow = float((boot > time_tol).mean())
        out["time_to_success"] = dict(champion_median=float(np.median(tb)), candidate_median=float(np.median(tc)), p_slower_than_tol=round(p_slow, 3))
        if p_slow > 0.5: blocked.append(f"candidate is probably >{100*time_tol:.0f}% slower to succeed (P={p_slow:.2f})")
    # interventions
    ib, ic = champ.get("intervened", 0), cand.get("intervened", 0)
    dr = RNG.beta(1 + ic, 1 + n_c - ic, 100_000) - RNG.beta(1 + ib, 1 + n_b - ib, 100_000)
    p_more = float((dr > interv_tol).mean())
    out["intervention_rate"] = dict(champion=round(ib / n_b, 3), candidate=round(ic / n_c, 3), p_worse_than_tol=round(p_more, 3))
    if p_more > 0.8: blocked.append(f"candidate needs the human clearly more often (P={p_more:.2f})")
    if p_worse >= reject_prob:
        out.update(decision="REJECT", reasons=[f"P(candidate worse than champion by more than {margin:.2f}) = {p_worse:.2f} >= {reject_prob}"] + blocked)
    elif min(n_b, n_c) < min_episodes:
        out.update(decision="CONTINUE", reasons=[f"only {min(n_b, n_c)} episodes in the smaller arm (< {min_episodes}); a decision now would be luck"] + blocked)
    elif p_noninf >= promote_prob and not blocked:
        out.update(decision="PROMOTE", reasons=[f"P(non-inferior within {margin:.2f}) = {p_noninf:.2f} >= {promote_prob}" + (f"; also IMPROVED (P(better)={p_better:.2f})" if p_better >= 0.9 else "")])
    else:
        out.update(decision="CONTINUE", reasons=([f"P(non-inferior) = {p_noninf:.2f} < {promote_prob}"] if p_noninf < promote_prob else []) + blocked)
    return out


def load_episodes(d: Path, version: str) -> dict:
    ep = dict(n=0, successes=0, intervened=0, success_times=[], outcomes=[])
    files = sorted(list(d.glob("episode_*.npz")) + list(d.glob("*/episode_*.npz")), key=lambda p: p.stat().st_mtime)
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("policy_version") != version or meta.get("outcome") not in ("success", "failure", "timeout"):
                continue
            t = z["t"]; iv = bool(z["is_intervention"].any())
        ep["n"] += 1; ep["outcomes"].append(meta["outcome"]); ep["intervened"] += int(iv)
        if meta["outcome"] == "success":
            ep["successes"] += 1; ep["success_times"].append(float(t[-1] - t[0]))
    return ep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schedule"); s.add_argument("--n", type=int, default=10, help="number of A/B PAIRS"); s.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("analyze")
    a.add_argument("--episodes-dir"); a.add_argument("--champion", help="version id of the champion (in meta.policy_version)"); a.add_argument("--candidate")
    a.add_argument("--counts", nargs=2, metavar=("CHAMP", "CAND"), help="e.g. 18/20 15/20 (successes/episodes), no files needed")
    a.add_argument("--margin", type=float, default=0.10); a.add_argument("--promote-prob", type=float, default=0.90); a.add_argument("--reject-prob", type=float, default=0.80)
    a.add_argument("--min-episodes", type=int, default=10); a.add_argument("--time-tol", type=float, default=0.20); a.add_argument("--interv-tol", type=float, default=0.15)
    a.add_argument("--stop-consecutive", type=int, default=3)
    a.add_argument("--registry"); a.add_argument("--version"); a.add_argument("--out")
    args = ap.parse_args()
    if args.cmd == "schedule":
        for i, arm in enumerate(schedule(args.n, args.seed), 1):
            print(f"{i:3d}  {arm}")
        return 0
    if args.counts:
        (sb, nb), (sc, nc) = [tuple(int(x) for x in c.split("/")) for c in args.counts]
        champ, cand = dict(n=nb, successes=sb), dict(n=nc, successes=sc)
    else:
        champ, cand = load_episodes(Path(args.episodes_dir), args.champion), load_episodes(Path(args.episodes_dir), args.candidate)
    res = decide(champ, cand, args.margin, args.promote_prob, args.reject_prob, args.min_episodes, args.time_tol, args.interv_tol, args.stop_consecutive)
    print(json.dumps(res, indent=1)); print("A/B DECISION:", res["decision"])
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    if args.registry and args.version and res["decision"] in ("PROMOTE", "REJECT", "STOP"):
        subprocess.run([sys.executable, str(Path(__file__).with_name("model_registry.py")), "--root", args.registry, "gate", args.version, "--name", "ab",
                        "--passed", "true" if res["decision"] == "PROMOTE" else "false", "--details", json.dumps({k: res[k] for k in ("decision", "reasons")})], check=True)
    return {"PROMOTE": 0, "CONTINUE": 3, "REJECT": 1, "STOP": 2}[res["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
