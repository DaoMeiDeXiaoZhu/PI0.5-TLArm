"""Offline critic pre-training for TCB705 (RECAP) on successful demos, with the fork's PI05RLPolicy critic.

Why: on our data the fork's default critic update (chunk-level TD(0) w/ target net, frozen critic layers) does NOT learn
task progress (held-out spearman(V, progress) 0.08-0.28 after 3500 steps; TD + all layers trainable even collapsed to
a flat V, -0.25). Regressing V(s) directly on the exact Monte-Carlo return of the demo (all demos are successes) does:
0.99 held-out spearman after 250 steps with all critic layers trainable (see smoke/remote_results). So the critic is
pre-trained here and then loaded into the learner via `policy.critic_pretrained_path` (critic AND critic_target).

Targets (chunk K=50, reward -1/reward_norm per chunk, 0 on the terminal chunk, discount gamma):
    --target mc : V(s_t) <- -(1/norm) * (1 - gamma^m) / (1 - gamma),  m = ceil((T-K-t)/K)      [recommended]
    --target td : fork TD(0):  r + gamma * V_target(s') * (1-done), clamp(max=0.05)            [kept for comparison]

Outputs (in --out): critic.safetensors (last), critic_best.safetensors (best held-out MAE vs MC return),
critic_meta.json (everything needed to rebuild the same critic + metrics), value_curves.png, eval_history.json.
"""
import argparse, json, math, os, re, time, random
import numpy as np
import torch
import torch.nn.functional as F

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.rl.rl_pi05 import PI05RLConfig, PI05RLPolicy, TrainableParamsConfig

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="/home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/dual_arm_fold_shorts_eef_quaternion_state16_global_top140")
ap.add_argument("--ckpt", default="/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/badcase/039000/pretrained_model")
ap.add_argument("--tokenizer", default="/home/ubuntu/lz/tcb_pi05_pipeline/cache/huggingface/paligemma-3b-pt-224")
ap.add_argument("--n-train-eps", type=int, default=160)
ap.add_argument("--n-eval-eps", type=int, default=16)
ap.add_argument("--stride", type=int, default=10)
ap.add_argument("--K", type=int, default=50)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--micro-bs", type=int, default=16)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--tau", type=float, default=0.005)
ap.add_argument("--gamma", type=float, default=0.97)
ap.add_argument("--reward-norm", type=float, default=5.0)
ap.add_argument("--critic-from-layer", type=int, default=0, help="0 = all critic layers trainable (best); 4 = fork default, all 4 frozen")
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--out", default="/home/ubuntu/lz/recap_fork/smoke/critic_run")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--target", choices=["td", "mc"], default="mc", help="td = fork TD(0) w/ target net; mc = regress on exact Monte-Carlo return of the (all-success) demo")
ap.add_argument("--frames-cache", default=None)
ap.add_argument("--cache-only", action="store_true")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
dev = torch.device("cuda"); BF16 = torch.bfloat16
K, S = args.K, args.stride
assert K % S == 0
log = open(os.path.join(args.out, "train.log"), "a")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

# ------------------------------------------------------------------ 1. data: frames + transitions
if args.frames_cache and os.path.exists(args.frames_cache):
    _c = torch.load(args.frames_cache, weights_only=False)
    need, lens, train_eps, eval_eps, IMG, STATE = _c['need'], _c['lens'], _c['train_eps'], _c['eval_eps'], _c['IMG'], _c['STATE']
    frame_keys = ['observation.images.global', 'observation.images.left_wrist', 'observation.images.right_wrist']
    N = len(need)
    P(f'loaded frame cache {args.frames_cache}: {N} frames, train eps {len(train_eps)}, eval eps {len(eval_eps)}')
else:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/tcb_shorts", root=args.dataset)
    eps = ds.meta.episodes
    n_eps = len(eps)
    starts = [int(eps[i]["dataset_from_index"]) for i in range(n_eps)]
    ends = [int(eps[i]["dataset_to_index"]) for i in range(n_eps)]
    lens = [e - s for s, e in zip(starts, ends)]
    P(f"dataset episodes={n_eps} frames={ds.num_frames}  len min/med/max={min(lens)}/{int(np.median(lens))}/{max(lens)}")
    valid = [i for i in range(n_eps) if lens[i] > 2 * K]
    rng = random.Random(args.seed)
    pick = rng.sample(valid, args.n_train_eps + args.n_eval_eps)
    train_eps, eval_eps = pick[: args.n_train_eps], pick[args.n_train_eps:]
    P("train eps", sorted(train_eps)); P("eval eps", sorted(eval_eps))

    frame_keys = ["observation.images.global", "observation.images.left_wrist", "observation.images.right_wrist"]
    from lerobot.policies.pi05_full.modeling_pi05 import resize_with_pad_torch

    need = {}   # (ep, t) -> slot
    for e in train_eps + eval_eps:
        T = lens[e]
        ts = set(range(0, T, S)) | {T - K, T - 1}
        for t in sorted(ts):
            need[(e, t)] = len(need)
    P(f"frames to decode: {len(need)}")

    class FrameDS(torch.utils.data.Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, i):
            (e, t), slot = self.items[i]
            it = ds[starts[e] + t]
            imgs = []
            for k in frame_keys:
                x = it[k].float()
                if x.dtype != torch.float32: x = x.float()
                if x.max() > 1.5: x = x / 255.0
                x = x.permute(1, 2, 0)[None]
                x = resize_with_pad_torch(x, 224, 224)[0].permute(2, 0, 1)
                imgs.append((x.clamp(0, 1) * 255).round().to(torch.uint8))
            return slot, torch.stack(imgs), it["observation.state"].float()

    items = sorted(need.items(), key=lambda kv: kv[1])
    N = len(items)
    IMG = torch.empty((N, 3, 3, 224, 224), dtype=torch.uint8)
    STATE = torch.empty((N, 16), dtype=torch.float32)
    t0 = time.time()
    loader = torch.utils.data.DataLoader(FrameDS(items), batch_size=None, num_workers=6, prefetch_factor=4)
    for j, (slot, im, st) in enumerate(loader):
        IMG[slot] = im; STATE[slot] = st
        if j % 500 == 0: P(f"  decoded {j}/{N}  {time.time()-t0:.0f}s")
    P(f"decoded {N} frames in {time.time()-t0:.0f}s, image RAM {IMG.numel()/1e9:.2f} GB")
    if args.frames_cache:
        torch.save(dict(need=need, lens={e: lens[e] for e in train_eps + eval_eps}, train_eps=train_eps, eval_eps=eval_eps, IMG=IMG, STATE=STATE), args.frames_cache)
        P(f'saved frame cache {args.frames_cache}')
    if args.cache_only:
        raise SystemExit(0)

def mc_return(T, t):
    """exact discounted return of a demo (all chunks -1/norm, terminal chunk 0) from frame t"""
    m = math.ceil(max(T - K - t, 0) / K)
    return -(1.0 / args.reward_norm) * (1 - args.gamma ** m) / (1 - args.gamma)

def make_trans(e):
    T = lens[e]; out = []
    for t in range(0, T - K + 1, S):     # grid chunks that end before the last frame
        if t + K <= T - 1 and t + K - 1 < T - 1:
            out.append((need[(e, t)], need[(e, t + K)], -1.0 / args.reward_norm, 0.0, mc_return(T, t)))
    out.append((need[(e, T - K)], need[(e, T - 1)], 0.0, 1.0, 0.0))   # terminal chunk: success, no bootstrap
    return out
TRAIN = [tr for e in train_eps for tr in make_trans(e)]
P(f"train transitions {len(TRAIN)} (terminal {sum(1 for t in TRAIN if t[3] > 0)})")

# text: critic prompt = "Task: ..., State: <32 discretized ints>;\n"  (no advantage), same as processor_pi05.py
from safetensors import safe_open
from safetensors.torch import load_file
nf = safe_open(os.path.join(args.ckpt, "policy_preprocessor_step_3_normalizer_processor.safetensors"), "pt")
q01, q99 = nf.get_tensor("observation.state.q01"), nf.get_tensor("observation.state.q99")
def norm_state(s):
    denom = q99 - q01
    denom = torch.where(denom == 0, torch.tensor(1e-8), denom)
    return 2.0 * (s - q01) / denom - 1.0
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(args.tokenizer)
TASK = "fold the shorts"
def prompt_of(state16):
    s = torch.nn.functional.pad(norm_state(state16), (0, 32 - 16)).numpy()
    d = np.digitize(s, bins=np.linspace(-1, 1, 257)[:-1]) - 1
    return f"Task: {TASK}, State: {' '.join(map(str, d))};\n"
t0 = time.time()
enc = tok([prompt_of(STATE[i]) for i in range(N)], max_length=200, padding="max_length", truncation=True, return_tensors="pt")
TOK, MASK = enc["input_ids"], enc["attention_mask"].bool()
P(f"tokenized {N} prompts in {time.time()-t0:.0f}s; mean len {MASK.sum(1).float().mean():.0f}")

# ------------------------------------------------------------------ 2. policy: actor from checkpoint, critic from actor
cfg = PI05RLConfig(
    dtype="bfloat16", chunk_size=50, n_action_steps=50, max_state_dim=32, max_action_dim=32,
    tokenizer_max_length=200, gradient_checkpointing=True, knowledge_insulation=True,
    critic_num_query_tokens=8, trainable_params=TrainableParamsConfig(critic_language_from_layer=args.critic_from_layer),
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
sd = load_file(os.path.join(args.ckpt, "model.safetensors"), device="cuda")
sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
missing, unexpected = policy.model.load_state_dict(sd, strict=False)
P(f"actor ckpt loaded: missing={len(missing)} unexpected={len(unexpected)}  {missing[:4]} {unexpected[:4]}")
del sd; torch.cuda.empty_cache()
policy.model.to(BF16)
policy._init_critic_from_actor()
policy.critic_target.load_state_dict(policy.critic.state_dict())
policy.critic_target.requires_grad_(False); policy.critic_target.eval()
policy.model.requires_grad_(False); policy.model.eval()
policy.critic.train()
c_params = []
for name, p in policy.critic.named_parameters():
    m = re.match(r"layers\.(\d+)\.", name)
    train = True if m is None else int(m.group(1)) >= args.critic_from_layer
    p.requires_grad_(train)
    if train: c_params.append(p)
P(f"critic total {sum(p.numel() for p in policy.critic.parameters())/1e6:.1f}M, trainable {sum(p.numel() for p in c_params)/1e6:.1f}M (from_layer={args.critic_from_layer})")
opt = torch.optim.AdamW(c_params, lr=args.lr)
embed = policy.model.paligemma_with_expert.paligemma.model.language_model.embed_tokens

@torch.no_grad()
def encode(slots):
    x = IMG[slots].to(dev).float() / 255.0 * 2.0 - 1.0            # [B,3cam,3,224,224]
    feats = torch.cat([policy.model.paligemma_with_expert.embed_image(x[:, c].to(BF16)) for c in range(3)], dim=1).detach()
    tk, mk = TOK[slots].to(dev), MASK[slots].to(dev)
    return feats, embed(tk).detach(), mk

@torch.no_grad()
def eval_episode(e):
    T = lens[e]
    ts = sorted(t for (ee, t) in need if ee == e)
    slots = [need[(e, t)] for t in ts]
    vs = []
    for i in range(0, len(slots), 16):
        f, te, mk = encode(slots[i:i + 16])
        vs.append(policy.critic(f, te, mk).float().squeeze(-1).cpu())
    return np.array(ts) / (T - 1), torch.cat(vs).numpy()

def evaluate(step, eps_list=None, tag="heldout"):
    from scipy.stats import spearmanr
    eps_list = eval_eps if eps_list is None else eps_list
    rows, curves = [], {}
    for e in eps_list:
        pr, v = eval_episode(e)
        curves[e] = (pr, v)
        T = lens[e]; ts = np.round(pr * (T - 1)).astype(int)
        g = np.array([mc_return(T, t) for t in ts])
        rows.append((spearmanr(pr, v)[0], v[pr < 0.1].mean(), v[(pr > 0.45) & (pr < 0.55)].mean(), v[-1], np.abs(v - g).mean()))
    r = np.array(rows)
    P(f"[eval {tag} @ {step}] spearman={r[:,0].mean():.3f}  V start={r[:,1].mean():.3f} mid={r[:,2].mean():.3f} end={r[:,3].mean():.3f}  MAE_vs_MC={r[:,4].mean():.3f}")
    return curves, dict(tag=tag, step=step, spearman=float(r[:, 0].mean()), v_start=float(r[:, 1].mean()), v_mid=float(r[:, 2].mean()), v_end=float(r[:, 3].mean()), mae_mc=float(r[:, 4].mean()))

def evaluate_both(step):
    c, m = evaluate(step); _, m2 = evaluate(step, train_eps[:8], "train")
    return c, [m, m2]

from safetensors.torch import save_file
def save_critic(name):
    sd = {k: v.detach().to(BF16).contiguous().cpu().clone() for k, v in policy.critic.state_dict().items()}
    save_file(sd, os.path.join(args.out, name))
best = {"mae": float("inf"), "step": None}
def maybe_save_best(step, m):
    if m["mae_mc"] < best["mae"]:
        best.update(mae=m["mae_mc"], step=step); save_critic("critic_best.safetensors")

# ------------------------------------------------------------------ 3. training loop (fork order: critic step, then Polyak)
hist, t0 = [], time.time()
curves, ms = evaluate_both(0); hist += ms; maybe_save_best(0, ms[0])
for step in range(1, args.steps + 1):
    stats = []
    for _ in range(args.accum):
        bt = random.sample(TRAIN, args.micro_bs)
        cur = [b[0] for b in bt]; nxt = [b[1] for b in bt]
        r = torch.tensor([b[2] for b in bt], device=dev, dtype=BF16)[:, None]
        d = torch.tensor([b[3] for b in bt], device=dev, dtype=BF16)[:, None]
        f, te, mk = encode(cur)
        v = policy.critic(f, te, mk)
        if args.target == "mc":
            target = torch.tensor([b[4] for b in bt], device=dev, dtype=BF16)[:, None]
        else:
            nf_, nte, nmk = encode(nxt)
            with torch.no_grad():
                nv = policy.critic_target(nf_, nte, nmk)
                target = (r + args.gamma * nv * (1 - d)).clamp(max=0.05)
        loss = F.mse_loss(v, target) / args.accum
        loss.backward()
        stats.append((loss.item() * args.accum, v.mean().item(), target.mean().item()))
    torch.nn.utils.clip_grad_norm_(c_params, 2.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    with torch.no_grad():   # Polyak, tau=0.005
        for pt, pc in zip(policy.critic_target.parameters(), policy.critic.parameters()):
            pt.lerp_(pc, args.tau)
    if step % 50 == 0:
        a = np.mean(stats, axis=0)
        P(f"step {step:5d} loss {a[0]:.4f} V {a[1]:+.3f} target {a[2]:+.3f}  {(time.time()-t0)/step:.2f}s/step")
    if step % args.eval_every == 0 or step == args.steps:
        curves, ms = evaluate_both(step); hist += ms; maybe_save_best(step, ms[0])

json.dump(hist, open(os.path.join(args.out, "eval_history.json"), "w"), indent=1)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for e, (pr, v) in curves.items(): ax.plot(pr, v, lw=1.2, label=f"ep{e}")
    n = np.arange(0, 30); ax.plot(1 - n / 27.0, -0.2 * (1 - args.gamma ** n) / (1 - args.gamma), "k--", lw=1, label="analytic (27 chunks)")
    ax.set_xlabel("episode progress"); ax.set_ylabel("V(s)"); ax.legend(fontsize=7); ax.set_title(f"held-out V(s), {args.target}, from_layer={args.critic_from_layer}, {args.steps} steps")
    fig.savefig(os.path.join(args.out, "value_curves.png"), dpi=120, bbox_inches="tight")
except Exception as ex:
    P("plot failed", ex)
save_critic("critic.safetensors")
meta = dict(
    critic_llm_depth=cfg.critic_llm_depth, critic_intermediate_size=cfg.critic_intermediate_size,
    critic_num_query_tokens=cfg.critic_num_query_tokens, critic_from_layer=args.critic_from_layer,
    target=args.target, gamma=args.gamma, reward_norm=args.reward_norm, K=args.K, stride=args.stride, steps=args.steps,
    lr=args.lr, n_train_eps=len(train_eps), n_eval_eps=len(eval_eps), train_eps=sorted(train_eps), eval_eps=sorted(eval_eps),
    actor_ckpt=os.path.abspath(args.ckpt), dataset=args.dataset, task=TASK, best=best,
    final_heldout=next(m for m in reversed(hist) if m["tag"] == "heldout"),
    final_train=next(m for m in reversed(hist) if m["tag"] == "train"),
    note="critic prompt = 'Task: <task>, State: <32 discretized normalized ints>;\\n' (no advantage); images letterboxed to 224",
)
json.dump(meta, open(os.path.join(args.out, "critic_meta.json"), "w"), indent=1)
P("done")
