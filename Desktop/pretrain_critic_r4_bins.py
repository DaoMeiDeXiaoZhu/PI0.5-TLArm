"""Round-4 critic: pi0.5-base SigLIP + first 6 Gemma layers + 201-bin HL-Gauss distributional head (fork / pi0.6 style).

Differences from the retired v6/v7 trainers (8 queries + MLP head, hard-label CE, actor-initialised):
  * backbone weights come from the ORIGINAL lerobot/pi05_base checkpoint (never a fine-tuned actor);
  * critic MLPs are the pretrained 16384-wide ones (critic_intermediate_size=None), not re-initialised 2048-wide;
  * 201 value queries (one per bin, init std 0.02) + a shared Linear(D->1) logit head, as in the fork's Pi05TransformerCritic;
  * targets are HL-Gauss soft labels (sigma = hl_sigma_ratio bin widths) of the exact Monte-Carlo chunk return;
    the exact terminal chunk is a one-hot (fork: terminal targets carry no estimation noise);
  * frames are decoded straight from the rollout npz + mp4 files (no LeRobot dataset needed).
Reward conventions are unchanged from v7 (gamma 0.97, K=50 chunk, -1/5 per chunk, failure terminal -48/5) so numbers are comparable.
"""
import argparse, json, math, os, re, time, random, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--rollouts", required=True, help="dir holding rl_record_*/episode_*.npz|mp4")
ap.add_argument("--annotations", required=True, help="round4_milestone_annotations.json ('rl_record_x/episode_n.npz' -> {outcome_confirmed,...})")
ap.add_argument("--base-ckpt", required=True, help="pi0.5-base snapshot dir (model.safetensors + config.json)")
ap.add_argument("--norm-ckpt", required=True, help="dir with policy_preprocessor_step_3_normalizer_processor.safetensors (state q01/q99 for the text prompt)")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--cache-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--holdout-frac", type=float, default=0.2)
ap.add_argument("--stride", type=int, default=25)
ap.add_argument("--K", type=int, default=50)
ap.add_argument("--max-ep-frames", type=int, default=9000)
ap.add_argument("--min-ep-frames", type=int, default=101)
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--micro-bs", type=int, default=16)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--gamma", type=float, default=0.97)
ap.add_argument("--reward-norm", type=float, default=5.0)
ap.add_argument("--terminal-failure-reward", type=float, default=-48.0)
ap.add_argument("--critic-llm-depth", type=int, default=6)
ap.add_argument("--num-bins", type=int, default=201)
ap.add_argument("--support-min", type=float, default=-10.0)
ap.add_argument("--support-max", type=float, default=0.0)
ap.add_argument("--hl-sigma-ratio", type=float, default=5.0)
ap.add_argument("--eval-every", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--cache-only", action="store_true")
ap.add_argument("--eval-ckpt", default=None, help="comma list of critic safetensors: evaluation only, no training")
ap.add_argument("--legacy-v7", action="store_true", help="eval-only: build the v7 critic (8 queries, 2048 MLP, MLP head, 201 bins on [-9.85,0.25])")
ap.add_argument("--train-vision", action="store_true", help="also train SigLIP tower + projector (fp32 master weights, bf16 autocast)")
ap.add_argument("--vision-lr", type=float, default=1e-5)
ap.add_argument("--log-every", type=int, default=50)
ap.add_argument("--no-initial-eval", action="store_true")
ap.add_argument("--eval-outcome", default="success", help="success|failure|all (eval-only mode)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True); os.makedirs(args.cache_dir, exist_ok=True)
RANK = int(os.environ.get("RANK", 0)); WORLD = int(os.environ.get("WORLD_SIZE", 1)); LOCAL = int(os.environ.get("LOCAL_RANK", 0))
if WORLD > 1:
    import torch.distributed as tdist
    torch.cuda.set_device(LOCAL); tdist.init_process_group("nccl")
random.seed(args.seed + RANK); np.random.seed(args.seed + RANK); torch.manual_seed(args.seed)  # same init on every rank, different sampling
K, S = args.K, args.stride
assert K % S == 0
log = open(os.path.join(args.out, "train.log"), "a") if RANK == 0 else None
def P(*a):
    if RANK != 0: return
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
LEGACY = args.legacy_v7
CAMS = ("global", "left_wrist", "right_wrist")
frame_keys = [f"observation.images.{c}" for c in CAMS]

# ------------------------------------------------------------------ 1. episodes, split, frame cache
ann = json.load(open(args.annotations))
episodes = []  # dicts: key, outcome, T
for key, v in sorted(ann.items()):
    if "/" not in key or v.get("outcome_confirmed") not in ("success", "failure"):
        continue
    base = os.path.join(args.rollouts, key[:-4])
    if not (os.path.exists(base + ".npz") and all(os.path.exists(f"{base}.{c}.mp4") for c in CAMS)):
        continue
    episodes.append(dict(key=key, base=base, outcome=v["outcome_confirmed"]))
P(f"annotated episodes with files: {len(episodes)}")

def scan(ep):
    import cv2
    z = np.load(ep["base"] + ".npz", allow_pickle=True)
    T = int(z["state"].shape[0])
    n = [int(cv2.VideoCapture(f"{ep['base']}.{c}.mp4").get(cv2.CAP_PROP_FRAME_COUNT)) for c in CAMS]
    return T, n

meta_path = os.path.join(args.cache_dir, "episodes.json")
if os.path.exists(meta_path):
    M = json.load(open(meta_path))
    eps_all = M["episodes"]
else:
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        scans = pool.map(scan, episodes)
    eps_all, dropped = [], []
    for ep, (T, n) in zip(episodes, scans):
        if min(n) < T or T < args.min_ep_frames or T > args.max_ep_frames:
            dropped.append((ep["key"], T, n)); continue
        eps_all.append(dict(key=ep["key"], base=ep["base"], outcome=ep["outcome"], T=T))
    P(f"dropped {len(dropped)} (short / long / video shorter than npz): {dropped[:5]}")
    # stratified split by (source dir, outcome)
    rng = random.Random(args.seed)
    groups = {}
    for i, e in enumerate(eps_all):
        groups.setdefault((e["key"].split("/")[0], e["outcome"]), []).append(i)
    for g in groups.values():
        rng.shuffle(g)
        nh = int(round(len(g) * args.holdout_frac))
        for j, i in enumerate(g):
            eps_all[i]["split"] = "eval" if j < nh else "train"
    # frame slots
    slot = 0
    for e in eps_all:
        T = e["T"]
        ts = sorted(set(range(0, T, S)) | {T - K, T - 1})
        e["ts"] = ts; e["slot0"] = slot; slot += len(ts)
    json.dump(dict(episodes=eps_all, N=slot), open(meta_path, "w"))
    M = dict(episodes=eps_all, N=slot)
N = M["N"]
IMG_PATH = os.path.join(args.cache_dir, "IMG.u8")
STATE_PATH = os.path.join(args.cache_dir, "STATE.npy")

def fill(e):
    import cv2
    img = np.memmap(IMG_PATH, dtype=np.uint8, mode="r+", shape=(N, 3, 3, 224, 224))
    want = {t: e["slot0"] + j for j, t in enumerate(e["ts"])}
    last = max(want)
    for ci, c in enumerate(CAMS):
        cap = cv2.VideoCapture(f"{e['base']}.{c}.mp4")
        for t in range(last + 1):
            ok, fr = cap.read()
            if not ok:
                raise RuntimeError(f"{e['key']} {c} ended at {t} < {last}")
            if t in want:
                if fr.shape[:2] != (224, 224):
                    fr = cv2.resize(fr, (224, 224))
                img[want[t], ci] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)  # recorder wrote RGB->BGR
        cap.release()
    img.flush()
    return e["key"]

if not os.path.exists(STATE_PATH + ".done"):
    t0 = time.time()
    np.memmap(IMG_PATH, dtype=np.uint8, mode="w+", shape=(N, 3, 3, 224, 224)).flush()
    st = np.zeros((N, 16), dtype=np.float32)
    for e in eps_all:
        z = np.load(e["base"] + ".npz", allow_pickle=True)
        st[e["slot0"]:e["slot0"] + len(e["ts"])] = z["state"][e["ts"]]
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        for j, _ in enumerate(pool.imap_unordered(fill, eps_all)):
            if j % 50 == 0: P(f"  decoded {j}/{len(eps_all)} eps  {time.time()-t0:.0f}s")
    np.save(STATE_PATH, st)
    open(STATE_PATH + ".done", "w").write("ok")
    P(f"frame cache built: {N} frames, {N*3*3*224*224/1e9:.1f} GB, {time.time()-t0:.0f}s")
if args.cache_only:
    sys.exit(0)

IMG = np.memmap(IMG_PATH, dtype=np.uint8, mode="r", shape=(N, 3, 3, 224, 224))
STATE = torch.from_numpy(np.load(STATE_PATH))
train_eps = [i for i, e in enumerate(eps_all) if e["split"] == "train"]
eval_eps = [i for i, e in enumerate(eps_all) if e["split"] == "eval"]
for nm, L in (("train", train_eps), ("eval", eval_eps)):
    P(f"{nm}: {len(L)} eps, success {sum(eps_all[i]['outcome']=='success' for i in L)} / failure {sum(eps_all[i]['outcome']=='failure' for i in L)}")
if RANK == 0:
    json.dump(dict(train=[eps_all[i]["key"] for i in train_eps], eval=[eps_all[i]["key"] for i in eval_eps]),
              open(os.path.join(args.out, "split.json"), "w"), indent=1)

# ------------------------------------------------------------------ 2. targets
def terminal_value(outcome):
    return 0.0 if outcome == "success" else args.terminal_failure_reward / args.reward_norm

def mc_return(T, t, outcome):
    m = math.ceil(max(T - K - t, 0) / K)
    return -(1.0 / args.reward_norm) * (1 - args.gamma ** m) / (1 - args.gamma) + (args.gamma ** m) * terminal_value(outcome)

def make_samples(i):
    e = eps_all[i]; T, outcome, s0 = e["T"], e["outcome"], e["slot0"]
    pos = {t: s0 + j for j, t in enumerate(e["ts"])}
    out = []
    for t in range(0, T - K + 1, S):
        if t + K - 1 < T - 1:
            out.append((pos[t], mc_return(T, t, outcome), 0.0))
    out.append((pos[T - K], terminal_value(outcome), 1.0))  # exact terminal chunk
    return out
TRAIN = [s for i in train_eps for s in make_samples(i)]
P(f"train samples {len(TRAIN)} (terminal {sum(s[2] > 0 for s in TRAIN)})")

# ------------------------------------------------------------------ 3. tokens
from safetensors import safe_open
from safetensors.torch import load_file, save_file
nf = safe_open(os.path.join(args.norm_ckpt, "policy_preprocessor_step_3_normalizer_processor.safetensors"), "pt")
q01, q99 = nf.get_tensor("observation.state.q01"), nf.get_tensor("observation.state.q99")
def norm_state(s):
    denom = q99 - q01
    denom = torch.where(denom == 0, torch.tensor(1e-8), denom)
    return 2.0 * (s - q01) / denom - 1.0
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(args.tokenizer)
def prompt_of(state16):
    s = torch.nn.functional.pad(norm_state(state16), (0, 32 - 16)).numpy()
    d = np.digitize(s, bins=np.linspace(-1, 1, 257)[:-1]) - 1
    return f"Task: fold the shorts, State: {' '.join(map(str, d))};\n"
t0 = time.time()
enc = tok([prompt_of(STATE[i]) for i in range(N)], max_length=200, padding="max_length", truncation=True, return_tensors="pt")
TOK, MASK = enc["input_ids"], enc["attention_mask"].bool()
P(f"tokenized {N} prompts in {time.time()-t0:.0f}s")

# ------------------------------------------------------------------ 4. model
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.rl.rl_pi05 import PI05RLConfig, PI05RLPolicy, TrainableParamsConfig
dev = torch.device("cuda"); BF16 = torch.bfloat16
cfg = PI05RLConfig(
    dtype="bfloat16", chunk_size=50, n_action_steps=50, max_state_dim=32, max_action_dim=32,
    tokenizer_max_length=200, gradient_checkpointing=True, knowledge_insulation=True,
    critic_num_query_tokens=8 if LEGACY else args.num_bins, critic_llm_depth=args.critic_llm_depth,
    **(dict(critic_num_bins=201, critic_bin_lo=-9.85, critic_bin_hi=0.25) if LEGACY else {}),
    critic_intermediate_size=2048 if LEGACY else None,  # full pretrained MLPs (copied), not the re-initialised 2048-wide ones
    trainable_params=TrainableParamsConfig(critic_language_from_layer=0),
    device="cuda", num_inference_steps=5, text_tokenizer_name=args.tokenizer,
)
cfg.input_features = {
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(16,)),
    **{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in frame_keys},
}
cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(16,))}
torch.set_default_dtype(BF16)
try:
    with torch.device("cuda"):
        policy = PI05RLPolicy(cfg)
finally:
    torch.set_default_dtype(torch.float32)
sd = load_file(os.path.join(args.base_ckpt, "model.safetensors"), device="cuda")
sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
missing, unexpected = policy.model.load_state_dict(sd, strict=False)
P(f"pi0.5-base loaded: missing={len(missing)} unexpected={len(unexpected)}  {missing[:4]} {unexpected[:4]}")
del sd; torch.cuda.empty_cache()
# pi0.5-base stores only the tied lm_head; embed_tokens must be copied from it or text embeddings stay random.
_pg = policy.model.paligemma_with_expert.paligemma
if any("language_model.embed_tokens" in m for m in missing):
    _pg.model.language_model.embed_tokens.weight.data.copy_(_pg.lm_head.weight.data)
    assert torch.equal(_pg.model.language_model.embed_tokens.weight, _pg.lm_head.weight)
    P("embed_tokens tied from lm_head (checked equal)")
else:
    assert LEGACY, missing
policy.model.to(BF16)
policy._init_critic_from_actor()

crit = policy.critic
hidden = crit.value_queries.shape[-1]
assert LEGACY or crit.num_query_tokens == args.num_bins
if not LEGACY:
  with torch.no_grad():
    crit.value_queries.normal_(0.0, 0.02)

class BinHead(nn.Module):
    """Shared Linear(D->1) on every query output -> one logit per bin (fork's bin_logit_head)."""
    def __init__(self, d, nb):
        super().__init__(); self.nb = nb; self.lin = nn.Linear(d, 1)
    def forward(self, x):  # x: [B, nb*D] (critic flattens the query outputs)
        return self.lin(x.reshape(x.shape[0], self.nb, -1)).squeeze(-1)
if not LEGACY:
    crit.value_head = BinHead(hidden, args.num_bins).to(dev, BF16)
if WORLD > 1:
    for _p in crit.parameters():
        tdist.broadcast(_p.data, src=0)
if not LEGACY: crit.num_bins = 0  # make the critic return raw head output [B, nb] (as the v6 trainer did)

bin_centers = torch.linspace(args.support_min, args.support_max, args.num_bins, device=dev, dtype=torch.float32)
bin_w = (args.support_max - args.support_min) / (args.num_bins - 1)
SIGMA = args.hl_sigma_ratio * bin_w
edges = 0.5 * (bin_centers[:-1] + bin_centers[1:])
P(f"bins {args.num_bins} on [{args.support_min}, {args.support_max}] width {bin_w:.4f}, HL-Gauss sigma {SIGMA:.4f}")

def hl_gauss(t):
    t = t.float().clamp(args.support_min, args.support_max)
    cdf = 0.5 * (1 + torch.erf((edges[None] - t[:, None]) / (SIGMA * math.sqrt(2))))
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf, torch.ones_like(cdf[:, :1])], dim=1)
    return cdf[:, 1:] - cdf[:, :-1]
def one_hot(t):
    return F.one_hot(torch.argmin((bin_centers[None] - t.float()[:, None]).abs(), dim=1), args.num_bins).float()
def logits_to_value(lg):
    return (torch.softmax(lg.float(), -1) * bin_centers[None]).sum(-1)

policy.critic_target = None  # MC regression: no target network
policy.model.requires_grad_(False); policy.model.eval()
crit.train()
c_params = [p for p in crit.parameters() if p.requires_grad]
P(f"critic trainable {sum(p.numel() for p in c_params)/1e6:.1f}M params; queries {args.num_bins}, layers {args.critic_llm_depth}")
vis_mods, v_params = [], []
if args.train_vision:
    _pgm = policy.model.paligemma_with_expert.paligemma.model
    vis_mods = [_pgm.vision_tower, _pgm.multi_modal_projector]
    for _m in vis_mods:
        _m.float(); _m.requires_grad_(True); _m.train()
    v_params = [q for _m in vis_mods for q in _m.parameters()]
    P(f"vision trainable {sum(q.numel() for q in v_params)/1e6:.1f}M params (fp32 master), lr {args.vision_lr}")
all_params = c_params + v_params
groups = [dict(params=c_params, scale=1.0)] + ([dict(params=v_params, scale=args.vision_lr / args.lr)] if v_params else [])
opt = torch.optim.AdamW(groups, lr=args.lr)
embed = policy.model.paligemma_with_expert.paligemma.model.language_model.embed_tokens

def encode(slots, grad=False):
    with torch.no_grad():
        x = torch.from_numpy(np.stack([IMG[s] for s in slots])).to(dev).float() / 255.0 * 2.0 - 1.0
        tk, mk = TOK[slots].to(dev), MASK[slots].to(dev)
        te = embed(tk).detach()
    with torch.set_grad_enabled(grad and args.train_vision), torch.autocast("cuda", dtype=BF16, enabled=args.train_vision):
        feats = torch.cat([policy.model.paligemma_with_expert.embed_image(x[:, c].to(BF16)) for c in range(3)], dim=1)
    return feats.to(BF16), te, mk

@torch.no_grad()
def eval_episode(i):
    e = eps_all[i]; slots = [e["slot0"] + j for j in range(len(e["ts"]))]
    vs = []
    for a in range(0, len(slots), 16):
        f, te, mk = encode(slots[a:a + 16])
        _o = crit(f, te, mk)
        vs.append(_o.float().reshape(-1).cpu() if LEGACY else logits_to_value(_o).cpu())
    return np.array(e["ts"]) / (e["T"] - 1), torch.cat(vs).numpy()

def evaluate(step, eps_list, tag):
    from scipy.stats import spearmanr, mannwhitneyu
    crit.eval(); rows, ends = [], {"success": [], "failure": []}; curves = {}
    local = []
    for i in eps_list[RANK::WORLD]:  # episodes sharded over ranks
        e = eps_all[i]; pr, v = eval_episode(i); curves[i] = (pr, v)
        T = e["T"]; ts = np.round(pr * (T - 1)).astype(int)
        g = np.array([mc_return(T, min(t, max(T - K, 0)), e["outcome"]) for t in ts])
        local.append(((spearmanr(pr, v)[0], v[pr < 0.1].mean(), v[(pr > 0.45) & (pr < 0.55)].mean(), v[-1], np.abs(v - g).mean()), e["outcome"]))
    if WORLD > 1:
        gathered = [None] * WORLD; tdist.all_gather_object(gathered, local); local = [x for g_ in gathered for x in g_]
    spo = {"success": [], "failure": []}
    for row, oc in local:
        rows.append(row); ends[oc].append(row[3]); spo[oc].append(row[0])
    crit.train()
    r = np.array(rows)
    m = dict(tag=tag, step=step, spearman=float(r[:, 0].mean()), v_start=float(r[:, 1].mean()), v_mid=float(r[:, 2].mean()),
             v_end=float(r[:, 3].mean()), mae_mc=float(r[:, 4].mean()))
    P(f"[eval {tag} @ {step}] spearman={m['spearman']:.3f} V start={m['v_start']:.3f} mid={m['v_mid']:.3f} end={m['v_end']:.3f} MAE_vs_MC={m['mae_mc']:.3f}")
    if spo["success"] and spo["failure"]:
        m.update(sp_succ=float(np.mean(spo["success"])), sp_fail=float(np.mean(spo["failure"])))
        P(f"[eval {tag} @ {step}] spearman by outcome: success {m['sp_succ']:+.3f} (ideal +1)  failure {m['sp_fail']:+.3f} (ideal -1)")
    if ends["success"] and ends["failure"]:
        p = mannwhitneyu(ends["success"], ends["failure"]).pvalue
        m.update(vend_succ=float(np.mean(ends["success"])), vend_fail=float(np.mean(ends["failure"])), mw_p=float(p))
        P(f"[eval {tag} @ {step}] V_end success(n={len(ends['success'])})={m['vend_succ']:.3f} failure(n={len(ends['failure'])})={m['vend_fail']:.3f} Mann-Whitney p={p:.2e}")
    return curves, m

def save_critic(name):
    if RANK != 0: return
    sdc = {k: v.detach().to(BF16).contiguous().cpu().clone() for k, v in crit.state_dict().items()}
    save_file(sdc, os.path.join(args.out, name))
    if args.train_vision:
        save_file({f"{n}.{k}": v.detach().to(BF16).contiguous().cpu().clone() for n, m_ in (("vision_tower", vis_mods[0]), ("multi_modal_projector", vis_mods[1])) for k, v in m_.state_dict().items()},
                  os.path.join(args.out, name.replace("critic", "vision")))
best = dict(mae=float("inf"), step=None)
if args.eval_ckpt:
    from scipy.stats import spearmanr
    sel = [i for i in range(len(eps_all)) if args.eval_outcome in ("all", eps_all[i]["outcome"])]
    for ck in args.eval_ckpt.split(","):
        crit.load_state_dict({k: v.to(dev) for k, v in load_file(ck).items()}, strict=True); crit.eval()
        local = []
        for i in sel[RANK::WORLD]:
            e = eps_all[i]; pr, v = eval_episode(i); T = e["T"]
            ts = np.round(pr * (T - 1)).astype(int)
            g = np.array([mc_return(T, min(t, max(T - K, 0)), e["outcome"]) for t in ts])
            local.append(dict(key=e["key"], split=e["split"], outcome=e["outcome"], T=T, sp_prog=float(spearmanr(pr, v)[0]),
                              sp_G=float(spearmanr(g, v)[0]), mae=float(np.abs(v - g).mean()), v_start=float(v[0]), v_end=float(v[-1]),
                              dec_v=[float(v[(pr >= d / 10) & (pr < (d + 1) / 10 + (1e-9 if d == 9 else 0))].mean()) if ((pr >= d / 10) & (pr < (d + 1) / 10 + (1e-9 if d == 9 else 0))).any() else float("nan") for d in range(10)],
                              dec_g=[float(g[(pr >= d / 10) & (pr < (d + 1) / 10 + (1e-9 if d == 9 else 0))].mean()) if ((pr >= d / 10) & (pr < (d + 1) / 10 + (1e-9 if d == 9 else 0))).any() else float("nan") for d in range(10)]))
        gathered = [None] * WORLD; tdist.all_gather_object(gathered, local) if WORLD > 1 else gathered.__setitem__(0, local)
        rows = [r for g_ in gathered for r in g_]
        if RANK == 0:
            json.dump(rows, open(os.path.join(args.out, f"evalonly_{args.eval_outcome}_{os.path.basename(ck)}.json"), "w"))
            for nm, f in (("train", lambda r: r["split"] == "train"), ("heldout", lambda r: r["split"] == "eval"), ("ALL", lambda r: True)):
                R = [r for r in rows if f(r)]
                if not R: continue
                a = np.array([r["sp_prog"] for r in R])
                P(f"[{os.path.basename(ck)}] {args.eval_outcome} {nm}: n={len(R)} spearman(progress,V) mean={a.mean():.3f} median={np.median(a):.3f} "
                  f"p10={np.percentile(a,10):.3f} frac>0.5={np.mean(a>0.5):.2f} frac<0={np.mean(a<0):.2f}  "
                  f"MAE_vs_MC={np.mean([r['mae'] for r in R]):.3f} V_start={np.mean([r['v_start'] for r in R]):.2f} V_end={np.mean([r['v_end'] for r in R]):.2f}")
    sys.exit(0)
hist, t0 = [], time.time()
eval_sub = eval_eps
train_sub = train_eps[:12]
def do_eval(step):
    global curves
    full = step == args.steps
    curves, m = evaluate(step, eval_sub, "heldout"); _, m2 = evaluate(step, train_sub, "train")
    hist.extend([m, m2])
    if step > 0 and step % 250 == 0: save_critic(f"critic_step{step:05d}.safetensors")
    if m["mae_mc"] < best["mae"]:
        best.update(mae=m["mae_mc"], step=step); save_critic("critic_best.safetensors")
    if RANK == 0: json.dump(hist, open(os.path.join(args.out, "eval_history.json"), "w"), indent=1)
if not args.no_initial_eval: do_eval(0)
for step in range(1, args.steps + 1):
    lr = args.lr * min(1.0, step / max(args.warmup, 1)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
    for g in opt.param_groups: g["lr"] = lr * g["scale"]
    stats = []
    for _ in range(args.accum):
        bt = random.sample(TRAIN, args.micro_bs)
        f, te, mk = encode([b[0] for b in bt], grad=True)
        logits = crit(f, te, mk).float()
        tgt = torch.tensor([b[1] for b in bt], device=dev, dtype=torch.float32)
        done = torch.tensor([b[2] for b in bt], device=dev).bool()
        dist = torch.where(done[:, None], one_hot(tgt), hl_gauss(tgt))
        loss = -(dist * F.log_softmax(logits, -1)).sum(-1).mean() / args.accum
        loss.backward()
        stats.append((loss.item() * args.accum, logits_to_value(logits).mean().item(), tgt.mean().item()))
    if WORLD > 1:
        for dt in (torch.bfloat16, torch.float32):  # fixed order: a set() iterates differently per rank and mismatches the collectives
            gl = [q.grad for q in all_params if q.grad is not None and q.grad.dtype == dt]
            if not gl: continue
            flat = torch._utils._flatten_dense_tensors(gl)
            tdist.all_reduce(flat); flat /= WORLD
            for g_, q in zip(gl, torch._utils._unflatten_dense_tensors(flat, gl)):
                g_.copy_(q)
    bad_c = sum(1 for q in c_params if q.grad is not None and not torch.isfinite(q.grad).all())
    bad_v = sum(1 for q in v_params if q.grad is not None and not torch.isfinite(q.grad).all())
    if bad_c or bad_v:
        P(f"step {step}: NON-FINITE grads BEFORE clip (critic {bad_c}/{len(c_params)}, vision {bad_v}/{len(v_params)}), "
          f"loss {stats[-1][0]:.4f} -> update skipped")
        gn = float("nan")
    else:
        gn = torch.nn.utils.clip_grad_norm_(all_params, 2.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    if step % args.log_every == 0:
        a = np.mean(stats, axis=0)
        P(f"step {step:5d} loss {a[0]:.4f} V {a[1]:+.3f} target {a[2]:+.3f} gn {gn:.2f} lr {lr:.2e} {(time.time()-t0)/step:.2f}s/step")
    if step % args.eval_every == 0 or step == args.steps:
        do_eval(step)
save_critic("critic.safetensors")
if RANK == 0:
    json.dump(dict(args=vars(args), best=best, n_train_eps=len(train_eps), n_eval_eps=len(eval_eps), world=WORLD,
                   final=hist[-2:]), open(os.path.join(args.out, "critic_meta.json"), "w"), indent=1)
P("done")
