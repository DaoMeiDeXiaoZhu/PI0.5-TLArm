#!/usr/bin/env python3
"""
policy_server.py  (运行于 conda lerobot 环境, Python 3.12, 无 rclpy)

职责 (RTC / Real-Time Chunking 异步推理版):
1. 加载 Pi0.5 微调模型 + 预/后处理器, 并开启 RTC (rtc_config + init_rtc_processor)。
2. 持有 ActionQueue (动作队列) + LatencyTracker (自动测推理延迟) + 最新观测缓存。
3. 后台推理线程持续运行 (对照 lerobot/rollout/inference/rtc.py 的 _rtc_loop):
   推理与执行重叠, 把上一段未执行的 leftover + 自动测得的 inference_delay 喂给
   predict_action_chunk, RTC 在去噪时把新 chunk 的开头对齐到 leftover, 实现无缝衔接。
4. ZMQ (REP) 每次请求: 用请求里的最新观测更新缓存 (= notify_observation),
   并从 ActionQueue 弹出「下一个待执行的单步动作」返回 (= get_action)。
   队列的消费索引 (last_index) 即执行进度, 由 bridge 的 15Hz 拉取节拍推进。

设计要点:
- 本 checkpoint 的 relative_actions_processor / absolute_actions_processor 均 disabled,
  postprocessor 仅做反归一化; 动作是 body-frame 增量链, 由 arm 节点累积成绝对位姿。
  因此无需 reanchor: leftover 直接用模型 raw 输出, 基准对齐由「RTC 跳过 delay 步」隐式完成。

与 ROS 完全解耦: 这里不 import rclpy, 只依赖 lerobot + zmq。
配套 ROS 侧: infer_bridge_node.py (运行于系统 Python 3.10 + ROS)。

依赖: 在 lerobot 环境里 `pip install pyzmq`
"""

import os
import sys
import math
import time
import pickle
import threading
import traceback

import numpy as np
import torch
import zmq

# LeRobot 相关依赖
from lerobot.policies import make_policy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

# RTC (Real-Time Chunking) 相关
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc import ActionQueue, LatencyTracker
from lerobot.policies.rtc.configuration_rtc import RTCConfig

# ==========================================
# 核心配置参数 (与原 model_infer_node 保持一致)
# ==========================================
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))

CHECKPOINT = "/home/user/outputs/三物品泛化纯遥操数据/040000/pretrained_model"
DATASET_REPO_ID = "lerobot_data624"
DATASET_ROOT = "/home/user/umidata/lerobot_data_15hz_combined_1to1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASK_INSTRUCTION = "Take the item from the table and place it in the basket"

LOCAL_TOKENIZER = "/home/user/lerobot/checkpoints/paligemma_tokenizer"

# 本地通信地址 (与 infer_bridge_node 一致)
ZMQ_ADDR = "tcp://127.0.0.1:5555"

# ── RTC 参数 ──────────────────────────────────────────────────────────────────
# RTC 总开关: True=启用实时分块引导 (平滑接缝); False=纯异步流式 (顺序追加, 无引导)。
# 诊断用: 关掉后若抓取变准, 说明是 RTC 引导牺牲了响应性; 若仍不准, 则与 RTC 无关 (模型/执行)。
RTC_ENABLED = True
# 控制频率 (Hz): 必须与训练数据帧率一致 (lerobot_data_15hz)。用于把推理延迟换算成步数。
FPS = 15.0
# 一致性平滑窗口 (步): RTC 让新 chunk 的前 EXECUTION_HORIZON 步对齐 leftover。
# 越大越平滑但响应越慢, 典型 8~20 (模型 chunk_size=50)。
EXECUTION_HORIZON = 16
# 一致性约束强度 (10-step flow matching 推荐 10.0)。
MAX_GUIDANCE_WEIGHT = 10.0
# 前缀注意力权重分布: EXP (推荐) / LINEAR / ONES / ZEROS。
PREFIX_ATTENTION_SCHEDULE = RTCAttentionSchedule.EXP
# EXP 曲线陡度 (仅 schedule=EXP 生效): >1 权重衰减更快、更早放开自由度=更跟手; =1 原始 EXP。
# 两端不变(起点全焊、终点全放开), 只让中间更陡。想更跟手就调大 (试 2~3)。
EXP_SCHEDULE_SHARPNESS = 1
# 当队列剩余 <= 该阈值时触发下一次推理 (留足缓冲避免队列见底导致卡顿)。
RTC_QUEUE_THRESHOLD = 45
# flow-matching 去噪步数 (越小越快, 近似线性加速; 精度略降。训练默认 10)。
# RTC 要求「单次推理延迟 < 一个 chunk 执行时长」(50步/15Hz≈3.33s), 否则队列必然见底。
NUM_INFERENCE_STEPS = 10



# ── 版本无关的 numpy 编解码 (绕开 pickle 对 numpy 内部模块的依赖) ──
# bridge(numpy 1.x) 与 server(numpy 2.x) 直接 pickle 数组会因 numpy._core 不兼容而失败,
# 故只传 裸字节 + dtype + shape, 两端 np.frombuffer 重建。两个文件须保持一致。
def _enc(a):
    a = np.ascontiguousarray(a)
    return {"b": a.tobytes(), "d": str(a.dtype), "s": tuple(a.shape)}


def _dec(t):
    return np.frombuffer(t["b"], dtype=np.dtype(t["d"])).reshape(t["s"]).copy()


def _normalize_prev_actions_length(prev_actions: torch.Tensor, target_steps: int) -> torch.Tensor:
    """把 RTC 前缀 (leftover) 填充/截断到固定步数 (对照官方实现, 利于稳定推理)。"""
    if prev_actions.ndim != 2:
        raise ValueError(f"Expected 2D [T, A] tensor, got shape={tuple(prev_actions.shape)}")
    steps, action_dim = prev_actions.shape
    if steps == target_steps:
        return prev_actions
    if steps > target_steps:
        return prev_actions[:target_steps]
    padded = torch.zeros((target_steps, action_dim), dtype=prev_actions.dtype, device=prev_actions.device)
    padded[:steps] = prev_actions
    return padded


def load_model():
    print(f"正在加载模型: {CHECKPOINT}")
    ds_meta = LeRobotDatasetMetadata(repo_id=DATASET_REPO_ID, root=DATASET_ROOT)
    cfg = PreTrainedConfig.from_pretrained(CHECKPOINT)
    cfg.pretrained_path = CHECKPOINT

    # ── 开启 RTC ──
    cfg.rtc_config = RTCConfig(
        enabled=RTC_ENABLED,
        execution_horizon=EXECUTION_HORIZON,
        max_guidance_weight=MAX_GUIDANCE_WEIGHT,
        prefix_attention_schedule=PREFIX_ATTENTION_SCHEDULE,
        exp_schedule_sharpness=EXP_SCHEDULE_SHARPNESS,
    )

    policy = make_policy(cfg, ds_meta=ds_meta)
    # make_policy 内部会在构造时按 cfg.rtc_config 初始化 rtc_processor; 这里再确保一次。
    policy.init_rtc_processor()

    # ── 关键: 关闭梯度检查点 ──
    # checkpoint 的 config.gradient_checkpointing=true, 加载时会启用梯度检查点 (训练省显存)。
    # 但 RTC 引导走 enable_grad + autograd.grad, 开着梯度检查点会在每个去噪步重算整个前向,
    # 导致推理慢数倍 (实测 ~5.7s)。推理阶段必须关闭。
    cfg.gradient_checkpointing = False
    if hasattr(policy, "model") and hasattr(policy.model, "gradient_checkpointing_disable"):
        policy.model.gradient_checkpointing_disable()
        print("已关闭梯度检查点 (RTC autograd 提速)")

    # 去噪步数旋钮: 实时性不够时下调 (如 5) 近似 2x 加速。
    policy.config.num_inference_steps = NUM_INFERENCE_STEPS

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=CHECKPOINT,
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": LOCAL_TOKENIZER}},
    )

    # 从数据集 metadata 自动检测模型需要的相机 key
    required_image_keys = {k for k in ds_meta.features if k.startswith("observation.images.")}
    print(f"模型加载成功! 设备: {DEVICE}, Chunk Size: {cfg.chunk_size}")
    print(f"RTC: enabled, execution_horizon={EXECUTION_HORIZON}, "
          f"max_guidance_weight={MAX_GUIDANCE_WEIGHT}, schedule={PREFIX_ATTENTION_SCHEDULE}, fps={FPS}")
    print(f"模型所需相机: {sorted(required_image_keys)}")

    policy = policy.to(DEVICE)
    policy.eval()
    return policy, preprocessor, postprocessor, required_image_keys


class PolicyServer:
    """异步 RTC 推理服务: 后台线程持续生成动作 chunk, ZMQ 主线程按请求弹出单步动作。"""

    def __init__(self):
        self.policy, self.preprocessor, self.postprocessor, self.required_image_keys = load_model()

        self.rtc_config = self.policy.config.rtc_config
        self.queue = ActionQueue(self.rtc_config)
        self.latency = LatencyTracker()

        # 最新观测缓存 (由 ZMQ 请求更新, 后台推理线程消费), 等价官方 notify_observation。
        self._obs = None
        self._obs_lock = threading.Lock()
        self._shutdown = threading.Event()

        self._infer_thread = threading.Thread(target=self._rtc_loop, daemon=True, name="RTCInference")

    # ────────────────────── 观测缓存 (主线程写) ──────────────────────
    def update_obs(self, msg):
        """用 ZMQ 请求里的观测更新缓存。msg: {task, state(enc), images{key:enc}}"""
        obs = {
            "task": msg.get("task", TASK_INSTRUCTION),
            "state": _dec(msg["state"]),
            "images": {k: _dec(v) for k, v in msg["images"].items()},
        }
        with self._obs_lock:
            self._obs = obs

    def _build_batch(self, obs):
        """把缓存观测转成模型输入 batch 并跑预处理 (Tokenizer / Normalize 等)。"""
        batch = {
            "task": [obs.get("task", TASK_INSTRUCTION)],
            "observation.state": torch.from_numpy(obs["state"]).unsqueeze(0).to(DEVICE),
        }
        for key, arr in obs["images"].items():
            if key not in self.required_image_keys:
                continue  # 跳过模型不需要的相机
            # uint8 [H,W,3] -> float [3,H,W] 归一化到 [0,1]
            tensor_img = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
            batch[key] = tensor_img.unsqueeze(0).to(DEVICE)
        return self.preprocessor(batch)

    # ────────────────────── 后台 RTC 推理线程 ──────────────────────
    def _rtc_loop(self):
        """对照 lerobot/rollout/inference/rtc.py 的 _rtc_loop: 推理与执行重叠。"""
        time_per_chunk = 1.0 / FPS
        consecutive_errors = 0
        print("RTC 推理线程已启动, 等待首帧观测...")

        while not self._shutdown.is_set():
            with self._obs_lock:
                obs = self._obs
            if obs is None:
                time.sleep(0.01)
                continue

            # 队列还很满 -> 不必急着推理, 让执行先消费 (背压)
            if self.queue.qsize() > RTC_QUEUE_THRESHOLD:
                time.sleep(0.005)
                continue

            try:
                t0 = time.perf_counter()
                idx_before = self.queue.get_action_index()
                prev_actions = self.queue.get_left_over()  # 模型空间 raw leftover (或 None)

                # 用历史最大延迟估计本次推理期间会消费多少步
                latency = self.latency.max()
                delay = math.ceil(latency / time_per_chunk) if latency else 0

                batch = self._build_batch(obs)

                if prev_actions is not None:
                    prev_actions = _normalize_prev_actions_length(prev_actions, EXECUTION_HORIZON)

                with torch.no_grad():
                    actions = self.policy.predict_action_chunk(
                        batch,
                        inference_delay=delay,
                        prev_chunk_left_over=prev_actions,
                    )

                # original: 模型 raw 输出 (供 RTC 下次做 leftover); processed: 反归一化后可执行动作
                original = actions.squeeze(0).clone()
                processed = self.postprocessor(actions).squeeze(0)

                new_latency = time.perf_counter() - t0
                new_delay = math.ceil(new_latency / time_per_chunk)
                self.latency.add(new_latency)

                # RTC 模式: 替换队列, 丢弃前 new_delay 步 (推理期间已被执行的部分)
                self.queue.merge(original, processed, new_delay, idx_before)
                consecutive_errors = 0

                print(f"[RTC] latency={new_latency*1000:.0f}ms delay={new_delay} "
                      f"prefix={'-' if prev_actions is None else prev_actions.shape[0]} "
                      f"qsize={self.queue.qsize()}")

            except Exception as e:
                consecutive_errors += 1
                print(f"推理失败 ({consecutive_errors}): {e}", file=sys.stderr)
                traceback.print_exc()
                time.sleep(0.5)

    # ────────────────────── 取下一步动作 (主线程读) ──────────────────────
    def next_action(self):
        """弹出下一个待执行的单步动作 (8D), 队列空则 None。等价官方 get_action。"""
        action = self.queue.get()
        if action is None:
            return None
        return action.detach().cpu().float().numpy().astype(np.float64)

    # ────────────────────── ZMQ 服务主循环 ──────────────────────
    def serve(self):
        self._infer_thread.start()

        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        sock.bind(ZMQ_ADDR)
        print(f"策略服务已就绪, 监听 {ZMQ_ADDR}, 等待 bridge 拉取...")

        try:
            while True:
                raw = sock.recv()
                try:
                    msg = pickle.loads(raw)
                    # 1) 更新最新观测 (= notify_observation)
                    self.update_obs(msg)
                    # 2) 弹出下一步动作 (= get_action), 推进执行进度索引
                    action = self.next_action()
                    reply = {
                        "ok": True,
                        "action": None if action is None else _enc(action),
                        "qsize": self.queue.qsize(),
                    }
                    sock.send(pickle.dumps(reply))
                except Exception as e:
                    # REP 必须对每个 recv 回复, 否则状态机卡死
                    print(f"请求处理失败: {e}", file=sys.stderr)
                    sock.send(pickle.dumps({"ok": False, "error": str(e)}))
        except KeyboardInterrupt:
            print("收到终止信号, 关闭策略服务...")
        finally:
            self._shutdown.set()
            sock.close(0)
            ctx.term()


def main():
    server = PolicyServer()
    server.serve()


if __name__ == "__main__":
    main()
