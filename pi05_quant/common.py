"""Shared harness for pi0.5 quantization study (round2 step 6000, RTX 5090)."""
import json, os, sys, tempfile, time
from pathlib import Path
import numpy as np

PIPE = Path("/home/ubuntu/lz/tcb_pi05_pipeline")
sys.path.insert(0, str(PIPE / "code" / "lerobot" / "src")) if ((PIPE / "code" / "lerobot" / "src").is_dir() and not os.environ.get("PI05_SERVER_LEROBOT")) else None
import torch
from lerobot.configs import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors

CKPT = Path("/home/ubuntu/pi05_round2_step006000/pretrained_model")
DATA = PIPE / "data/lerobot_v3/dual_arm_fold_shorts_eef_quaternion_state16_global_top140"
REPO = "local/tcb705_dual_fold_shorts"
TOK = PIPE / "cache/huggingface/paligemma-3b-pt-224"
TASK = "fold clothes"
IMG_KEYS = ["observation.images.global", "observation.images.left_wrist", "observation.images.right_wrist"]


def load_cfg():
    try:
        return PreTrainedConfig.from_pretrained(CKPT)
    except Exception:
        d = json.loads((CKPT / "config.json").read_text())
        d.pop("pre_chunked_action", None)
        tmp = Path(tempfile.mkdtemp()); (tmp / "config.json").write_text(json.dumps(d))
        return PreTrainedConfig.from_pretrained(tmp)


def load_policy(device="cuda"):
    cfg = load_cfg(); cfg.pretrained_path = str(CKPT)
    ds = LeRobotDataset(REPO, root=DATA)
    policy = make_policy(cfg, ds_meta=ds.meta).to(device).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=str(CKPT), dataset_stats=ds.meta.stats,
        preprocessor_overrides={"device_processor": {"device": device},
                                "tokenizer_processor": {"tokenizer_name": str(TOK)}})
    return cfg, ds, policy, pre, post


def pick_frames(ds, n, seed=0):
    """n frames spread over distinct episodes (deterministic)."""
    rng = np.random.default_rng(seed)
    eps = rng.choice(ds.meta.total_episodes, size=min(n, ds.meta.total_episodes), replace=False)
    out = []
    for e in sorted(eps):
        r = ds.meta.episodes[int(e)]
        a, b = int(r["dataset_from_index"]), int(r["dataset_to_index"])
        out.append(int(rng.integers(a, max(a + 1, b - 50))))
    return out


def make_obs(item, device="cuda"):
    o = {"task": [TASK], "observation.state": item["observation.state"].unsqueeze(0).to(device)}
    for k in IMG_KEYS:
        o[k] = item[k].unsqueeze(0).to(device)
    return o


class StageTimer:
    """Wrap model methods with cuda-synced timers: vision+embed / prefix(VLM) / denoise."""
    def __init__(self, model, wrap_denoise=True):
        self.t = {"embed_prefix": [], "prefix_vlm": [], "denoise": []}
        m = model
        def wrap(obj, name, key, cond=None):
            f = getattr(obj, name)
            def g(*a, **k):
                if cond is not None and not cond(a, k):
                    return f(*a, **k)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                r = f(*a, **k)
                torch.cuda.synchronize(); self.t[key].append((time.perf_counter() - t0) * 1e3)
                return r
            setattr(obj, name, g)
        wrap(m, "embed_prefix", "embed_prefix")
        if wrap_denoise: wrap(m, "denoise_step", "denoise")
        wrap(m.paligemma_with_expert, "forward", "prefix_vlm",
             cond=lambda a, k: k.get("inputs_embeds", [1, 1])[1] is None)

    def summary(self, n_frames):
        s = {k: float(np.sum(v) / n_frames) for k, v in self.t.items()}
        s["total_model"] = sum(s.values()); return s
