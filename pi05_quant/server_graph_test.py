"""In-process integration test of RtcPolicyServer + graph mode (no robot, no ZMQ). Usage: server_graph_test.py <jac 0|1> <exact|fast>"""
import os, sys, json, time, importlib
jac, mode = sys.argv[1], sys.argv[2]
os.environ["RTC_FULL_JACOBIAN"] = jac
FP8 = sys.argv[3] if len(sys.argv) > 3 else ""
os.environ["RTC_FP8"] = FP8
BASE = "/home/ubuntu/lz/sjn/tcb705_dual_sdk_infer"
sys.path[:0] = [BASE + "/src", "/home/ubuntu/pi05_quant"]
import numpy as np, torch
import rtc_full_jacobian as RF
mod = importlib.import_module("tcb705_dual_sdk_infer.rtc_policy_server")
DS = "/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340"
sys.argv = ["x", "--config", BASE + "/config/finetune_test.generated.json", "--contract", "eef",
  "--checkpoint", "/home/ubuntu/pi05_round2_step006000/pretrained_model", "--dataset-root", DS,
  "--repo-id", "local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340",
  "--rtc-fps", "30", "--rtc-execution-horizon", "30", "--rtc-max-guidance-weight", "10", "--rtc-queue-threshold", "30",
  "--rtc-num-inference-steps", "10", "--rtc-attention-schedule", "ONES", "--rtc-executable-blend-steps", "0",
  "--official-rtc-semantics", "--process-isolated-action-frontend", "--stream-policy-mode", "rtc", "--temporal-blend-steps", "12"]
args = mod.parse_args(); server = mod.RtcPolicyServer(args, mod.load_config(args.config))
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(args.repo_id or "x", root=DS)
def obs_at(i):
    it = ds[i]; im = {k: (it[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for k in it if k.startswith("observation.images.")}
    return {"state": it["observation.state"].numpy().astype(np.float32), "images": im, "task": "Fold the shorts"}
idx = [int(i) for i in np.linspace(100, len(ds) - 100, 12)]; D = 5
def call(batch, left):
    with torch.no_grad(): return server.policy.predict_action_chunk(batch, inference_delay=D, prev_chunk_left_over=left)
def pre_noise(): torch.manual_seed(0)
batches = [server._build_batch(obs_at(i)) for i in idx]
(RF.apply if jac == "1" else RF.revert)()
# eager reference (server code path)
ref, ref_t, lefts, refp, gp = [], [], [], [], []
for b in batches:
    pre_noise()
    with torch.no_grad(): raw = server.policy.predict_action_chunk(b)
    left = mod._normalize_prev_actions_length(raw[0, D:].clone(), 30); lefts.append(left)
    pre_noise(); torch.cuda.synchronize(); t0 = time.perf_counter(); out = call(b, left); torch.cuda.synchronize()
    ref_t.append((time.perf_counter() - t0) * 1e3); ref.append(out.float().cpu().numpy()); refp.append(server.postprocessor(out)[0].float().cpu().numpy())
# record real call signature seen by the model, then enable graph
import graphed_rtc, graphed_rtc_server
seen = {}
_orig_run = graphed_rtc.RTCGraph.run
def run(self, images, img_masks, tokens, masks, noise, **kw):
    seen.setdefault("sig", [(tuple(t.shape), str(t.dtype)) for t in [*images, *img_masks, tokens, masks, noise]]); return _orig_run(self, images, img_masks, tokens, masks, noise, **kw)
graphed_rtc.RTCGraph.run = run
mem_before = torch.cuda.memory_allocated() / 2**30
t0 = time.time(); fg = graphed_rtc_server.warm(server, mode); build_s = time.time() - t0
torch.cuda.synchronize(); mem_after = torch.cuda.memory_allocated() / 2**30
n_v = fg.s_imgs.shape[0]
built = [(tuple(t.shape), str(t.dtype)) for t in [*fg.s_imgs, fg.s_tokens, fg.s_lmask, fg.s_noise]]
built = built[:n_v] + [((1,), str(fg.s_imask.dtype))] * n_v + built[n_v:]
out_g, ts = [], []
for b, left in zip(batches, lefts):
    pre_noise(); torch.cuda.synchronize(); t0 = time.perf_counter(); o = call(b, left); torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1e3); out_g.append(o.float().cpu().numpy()); gp.append(server.postprocessor(o)[0].float().cpu().numpy())
    pre_noise(); o2 = server.policy.predict_action_chunk(b) if False else None
ref, out_g = np.concatenate(ref), np.concatenate(out_g)
ref_n = ref[..., :16]; og = out_g[..., :16]
from metrics import metrics
mm = metrics(np.stack(gp), np.stack(refp))
print(json.dumps({"fp8": FP8 or "none", "gpu_gib_before_after": [round(mem_before, 2), round(mem_after, 2)], "vs_bf16_eager_real_units": {k: round(v, 3) for k, v in mm.items()}, "jacobian": jac, "mode": mode, "graph_build_s": round(build_s, 1), "eager_ms": round(float(np.mean(ref_t[2:])), 1), "graph_ms": round(float(np.mean(ts[2:])), 1),
    "max_abs_diff_normalized": float(np.abs(out_g - ref).max()), "mean_abs_diff_normalized": float(np.abs(out_g - ref).mean()),
    "real_inputs_match_graph_buffers": seen.get("sig") == built, "real_sig": seen.get("sig")[:1] + seen.get("sig")[-3:]}))
