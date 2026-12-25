#!/usr/bin/env python3
"""π0.5 交互式工具：数据转换 / 本地训练 / 服务器训练。

菜单风格参照 zbl/data_tols/data_tools_bundle/data_tools.py（input() 提示 + 方括号默认值）。
本工具只负责「问参数 → 拼命令 → 执行」，真正干活的还是 1_数据转换/、2_服务器训练/ 里的脚本，
以及本机 code/lerobot 里 lerobot-train 本身——不重新实现任何转换或训练逻辑。

    python3 pi05_wizard.py                 # 交互菜单
    PIPELINE=/你的/tcb_pi05_pipeline python3 pi05_wizard.py
"""
import glob
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_pipeline() -> str:
    """PIPELINE 环境变量优先；否则在几个常见位置里找第一个带 code/lerobot/src 的 tcb_pi05_pipeline。"""
    if os.environ.get("PIPELINE"):
        return os.environ["PIPELINE"]
    candidates = [
        os.path.expanduser("~/lz/tcb_pi05_pipeline"),
        os.path.join(os.path.dirname(HERE), "tcb_pi05_pipeline"),   # 与本目录同级，例如 ~/vla/tcb_pi05_pipeline
        os.path.expanduser("~/vla/tcb_pi05_pipeline"),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "code/lerobot/src")):
            return c
    return candidates[0]


PIPELINE = _find_pipeline()
LEROBOT_SRC = os.path.join(PIPELINE, "code/lerobot/src")
CONVERT_LOCAL = os.path.join(HERE, "1_数据转换/本地")
CONVERT_SRV = os.path.join(HERE, "1_数据转换/服务器")
CONDA_ENV = os.environ.get("LEROBOT_CONDA_ENV", "lerobot_pi05")
CONDA_ENV_BIN = os.path.expanduser(f"~/miniconda3/envs/{CONDA_ENV}/bin")
CONDA_PY = os.path.join(CONDA_ENV_BIN, "python")

AUG_OPTIONS = [  # 名字, 说明, 默认 kwargs（照抄 lerobot 里 ImageTransformsConfig 的默认值）
    ("brightness", "亮度抖动", {"brightness": [0.8, 1.2]}, "ColorJitter"),
    ("contrast", "对比度抖动", {"contrast": [0.8, 1.2]}, "ColorJitter"),
    ("saturation", "饱和度抖动", {"saturation": [0.5, 1.5]}, "ColorJitter"),
    ("hue", "色调抖动", {"hue": [-0.05, 0.05]}, "ColorJitter"),
    ("sharpness", "锐度抖动", {"sharpness": [0.5, 1.5]}, "SharpnessJitter"),
    ("affine", "小幅平移/旋转", {"degrees": [-5.0, 5.0], "translate": [0.05, 0.05]}, "RandomAffine"),
]

ACTION_TYPES = [  # key, 菜单文字, 文件名里用的短标签
    ("joint_abs", "绝对关节（joint target）", "abs_joint"),
    ("eef_abs", "绝对末端位姿（EEF pose）", "abs_eef"),
    ("eef_rel", "相对末端位姿（delta EEF pose）", "rel_eef"),
]


# ---------- 小工具：输入 ----------

def ask(prompt, default=""):
    raw = input(f"{prompt} [{default}]: ").strip()
    return raw if raw else default


def ask_int(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    return int(raw) if raw else default


def ask_yes_no(prompt, default_no=True):
    suffix = "y/N" if default_no else "Y/n"
    raw = input(f"{prompt} [{suffix}]: ").strip().lower()
    if not raw:
        return not default_no
    return raw.startswith("y")


def ask_choice(prompt, options):
    """options: [(key, label), ...]，回车选第 1 个。返回 key。"""
    print(prompt)
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}) {label}")
    raw = input(f"输入序号 [1]: ").strip()
    idx = int(raw) - 1 if raw else 0
    if not (0 <= idx < len(options)):
        print("无效序号，用默认第 1 项"); idx = 0
    return options[idx][0]


def ask_multiselect(prompt, options):
    """options: [(key, label), ...]。输入如 '1 3 4' 或 '1,3,4'；回车 = 全选。返回 [key, ...]。"""
    print(prompt)
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}) {label}")
    raw = input("输入序号（空格/逗号分隔，回车=全选）: ").strip()
    if not raw:
        return [k for k, _ in options]
    idxs = [int(x) - 1 for x in raw.replace(",", " ").split()]
    return [options[i][0] for i in idxs if 0 <= i < len(options)]


def ask_multi_paths(prompt):
    """每行一个路径，空行结束。支持一行内多个（空格/逗号分隔）。"""
    print(f"{prompt}（每行一个，可一行多个用空格/逗号分隔；空行结束）：")
    paths = []
    while True:
        raw = input("  > ").strip()
        if not raw:
            break
        paths += [p for p in raw.replace(",", " ").split() if p]
    return [os.path.expanduser(p) for p in paths]


def run(cmd, env=None, cwd=None):
    print("\n将要执行：\n  " + " ".join(cmd) + "\n")
    if not ask_yes_no("确认执行？", default_no=False):
        print("已取消。"); return 1
    return subprocess.call(cmd, env={**os.environ, **(env or {})}, cwd=cwd)


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------- 菜单 1：数据转换 ----------

def expand_hdf5_paths(paths):
    """目录 -> 递归找 episode*/data.hdf5；直接给 .hdf5 文件 -> 原样保留。"""
    files = []
    for p in paths:
        if os.path.isfile(p) and p.endswith(".hdf5"):
            files.append(p)
        elif os.path.isdir(p):
            found = sorted(glob.glob(os.path.join(p, "**", "data.hdf5"), recursive=True))
            if not found:
                print(f"  警告：{p} 下没找到 episode*/data.hdf5")
            files += found
        else:
            print(f"  警告：路径不存在，跳过: {p}")
    return files


def menu_convert():
    print("\n== 数据转换 ==")
    raw_paths = ask_multi_paths("数据路径（目录或 data.hdf5 文件，可多个）")
    if not raw_paths:
        print("没有输入路径，取消。"); return
    hdf5_files = expand_hdf5_paths(raw_paths)
    if not hdf5_files:
        print("没有找到任何 data.hdf5，取消。"); return
    print(f"共找到 {len(hdf5_files)} 个 episode。")

    action_key = ask_choice("动作类型：", [(k, v) for k, v, _ in ACTION_TYPES])
    tag = next(t for k, _, t in ACTION_TYPES if k == action_key)

    default_name = f"lerobot_v3_{tag}_{timestamp()}"
    default_root = os.path.join(PIPELINE, "data/lerobot_v3")
    out_root = os.path.expanduser(ask("输出路径", default_root))
    out_name = ask("输出文件名（数据集目录名）", default_name)
    dataset_root = os.path.join(out_root, out_name)
    repo_id = f"local/{out_name}"

    env = {"PYTHONPATH": LEROBOT_SRC}

    if action_key == "joint_abs":
        # 关节转换器复用 EEF 转换器的 build_parser，两个脚本必须放在同一目录下才能互相找到；
        # 本仓库只带了 EEF 那份，关节那份只在 pipeline 里，直接调用 pipeline 里的原件。
        conv = os.path.join(
            PIPELINE, "src/tcb_pi05/double_pipeline/umi/convert",
            "convert_to_lerobot_v3_joint_target_contact_gripper.py",
        )
        if not os.path.isfile(conv):
            print(f"找不到关节转换器：{conv}"); return
        cmd = [CONDA_PY, conv, "--hdf5-path", *hdf5_files,
               "--dataset-root", dataset_root, "--repo-id", repo_id]
        rc = run(cmd, env=env)
        if rc == 0:
            print(f"\n完成：{dataset_root}")
        return

    # EEF：先转成绝对位姿；选了「相对」的话，绝对结果落到一个临时目录，再后处理成 delta
    # 注意：直接跑 pipeline 里的 convert_to_lerobot_v3_eef_quaternion_2.py 原件会报
    # ModuleNotFoundError（它自己反推 LeRobot 源码路径的逻辑有 bug，parents[3] 算错目录，
    # 这是脚本本身的问题、不是这次改出来的）。用同目录下的兼容启动器绕开，已经实测验证过。
    conv = os.path.join(CONVERT_LOCAL, "run_convert_to_lerobot_v3_eef_quaternion_2_compat.py")
    if not os.path.isfile(conv):
        print(f"找不到 EEF 转换器启动器：{conv}"); return
    abs_root = dataset_root + "__abs_stage" if action_key == "eef_rel" else dataset_root
    abs_repo = repo_id + "_abs_stage" if action_key == "eef_rel" else repo_id
    cmd = [CONDA_PY, conv, "--hdf5-path", *hdf5_files,
           "--dataset-root", abs_root, "--repo-id", abs_repo]
    rc = run(cmd, env={**env, "TCB_PI05_PIPELINE": PIPELINE})
    if rc != 0:
        print("转换失败，未继续。"); return

    if action_key == "eef_rel":
        rebase = os.path.join(CONVERT_LOCAL, "rebase_to_delta_action.py")
        if not os.path.isfile(rebase):
            print(f"缺少 {rebase}（相对动作后处理脚本），绝对版本已生成在 {abs_root}"); return
        task_text = ask("任务文本（写入数据集）", "Fold the shorts")
        cmd2 = [CONDA_PY, rebase, abs_root, abs_repo, dataset_root, repo_id, task_text]
        rc = run(cmd2, env={**env, "PIPELINE_LEROBOT_SRC": LEROBOT_SRC})
        if rc == 0:
            print(f"\n完成（相对动作）：{dataset_root}")
            print(f"（中间的绝对版本留在 {abs_root}，确认没问题后可以自己删）")
    else:
        print(f"\n完成：{dataset_root}")


# ---------- 菜单 2 / 3：训练（本地 / 服务器共用这一套问答） ----------

def build_aug_json():
    keys = ask_multiselect("数据增强：选哪几种（会随机组合应用）", [(k, v) for k, v, _, _ in AUG_OPTIONS])
    tfs = {k: {"weight": 1.0, "type": t, "kwargs": kw} for k, v, kw, t in AUG_OPTIONS if k in keys}
    return keys, json.dumps(tfs, separators=(",", ":"))


def ask_training_common(default_out_root, tag_prefix, default_policy_path, is_remote=False, scope_fixed=None):
    """is_remote=True（服务器训练）时跳过本地文件存在性检查——那些路径是在远程服务器上的，
    本机文件系统上当然找不到，检查了只会误报（实测踩过：误报的确认问题会把后续输入错位）。"""
    dataset_root = os.path.expanduser(ask("训练数据集路径（LeRobot v3 数据集目录）"))
    if not is_remote and not os.path.isfile(os.path.join(dataset_root, "meta/info.json")):
        print(f"警告：{dataset_root}/meta/info.json 不存在，这可能不是一个转换好的数据集。")
        if not ask_yes_no("仍然继续？", default_no=True):
            return None

    # 继续训练 = lerobot 官方的 resume 机制：接着已有输出目录里的 step/优化器状态往后训，
    # 不是随便拿个 checkpoint 当新的基座模型（那种用法走下面 else 分支，把 checkpoint 的
    # pretrained_model 目录填进「基座模型路径」就行）。
    resume = ask_yes_no("是否继续训练（从已有的训练输出目录恢复，接着上次的 step 往后训）？")
    policy_path, config_path, name, out_dir = None, None, None, None
    if resume:
        out_dir = os.path.expanduser(ask("已有的训练输出目录（里面要有 checkpoints/last）"))
        config_path = os.path.join(out_dir, "checkpoints/last/pretrained_model/train_config.json")
        if not is_remote and not os.path.isfile(config_path):
            print(f"警告：没找到 {config_path}，这个目录可能不是一次完整训练的输出。")
            if not ask_yes_no("仍然继续？", default_no=True):
                return None
        name = os.path.basename(out_dir.rstrip("/"))
    else:
        policy_path = ask("基座模型路径（预训练模型，本地路径或 HF repo id）", default_policy_path)

    aug_keys, aug_json = ([], None)
    if ask_yes_no("是否需要数据增强？"):
        aug_keys, aug_json = build_aug_json()
        if not aug_keys:
            aug_json = None

    save_freq = ask_int("多少步保存一次 checkpoint", 3000)
    steps_hint = "（继续训练时这里填“训到第几步为止”，不是“再训多少步”）" if resume else ""
    steps = ask_int(f"训练多少步{steps_hint}", 50000)
    if scope_fixed:
        scope_key = scope_fixed
        print(f"微调范围：{'只微调动作头（冻结 VLM 主干）' if scope_fixed == 'action_only' else '全量微调'}（固定）")
    else:
        scope_key = ask_choice("微调范围：", [("full", "全量微调（整个模型都训）"), ("action_only", "只微调动作头（冻结 VLM 主干）")])

    if not resume:
        tag = f"{tag_prefix}_{scope_key}" + ("_aug" if aug_keys else "")
        name = f"pi05_{tag}_{timestamp()}"
        out_dir = os.path.expanduser(ask("输出路径", os.path.join(default_out_root, name)))

    return dict(dataset_root=dataset_root, aug_keys=aug_keys, aug_json=aug_json,
                save_freq=save_freq, steps=steps, scope_key=scope_key, out_dir=out_dir, name=name,
                resume=resume, config_path=config_path, policy_path=policy_path)


def build_train_args(p, repo_id):
    args = [
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={p['dataset_root']}",
        "--policy.type=pi05",
    ]
    if p["resume"]:
        args += ["--resume=true", f"--config_path={p['config_path']}"]
    else:
        args += [f"--policy.pretrained_path={p['policy_path']}"]
    args += [
        f"--output_dir={p['out_dir']}",
        f"--job_name={p['name']}",
        f"--steps={p['steps']}",
        f"--save_freq={p['save_freq']}",
        "--batch_size=32",
        f"--policy.train_expert_only={'true' if p['scope_key'] == 'action_only' else 'false'}",
        "--policy.dtype=bfloat16",
        "--policy.gradient_checkpointing=true",
        "--policy.chunk_size=50",
        "--policy.n_action_steps=50",
        "--policy.optimizer_lr=2.5e-5",
        "--wandb.enable=false",
        "--policy.push_to_hub=false",
        "--log_freq=100",
    ]
    if p["aug_json"]:
        args += ["--dataset.image_transforms.enable=true",
                 f"--dataset.image_transforms.max_num_transforms={len(p['aug_keys'])}",
                 f"--dataset.image_transforms.tfs={p['aug_json']}"]
    return args


def menu_train_local():
    print("\n== 本地训练 ==")
    default_policy = os.path.join(PIPELINE, "cache/huggingface/pi05_base_tcb705_dual_local")
    # 本机 32GB 显卡放不下全量微调（.174 上 batch 32 全量实测 OOM），本地训练固定只训动作头。
    p = ask_training_common(os.path.join(PIPELINE, "outputs/lerobot"), "local", default_policy, scope_fixed="action_only")
    if p is None:
        return
    dataset_name = os.path.basename(p["dataset_root"].rstrip("/"))
    lerobot_train = os.path.join(CONDA_ENV_BIN, "lerobot-train")
    cmd = [lerobot_train] + build_train_args(p, f"local/{dataset_name}")
    # 离线：底座和 paligemma 分词器都从 HF_HOME 缓存读。否则 lerobot 会先尝试连 huggingface.co，
    # 连不上的机器（实测 .174）会卡在 TCP 超时上好几分钟。
    env = {"PYTHONPATH": LEROBOT_SRC, "PYTHONNOUSERSITE": "1", "TOKENIZERS_PARALLELISM": "false",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HOME": os.path.join(PIPELINE, "cache/huggingface"),
           "HF_LEROBOT_HOME": os.path.join(PIPELINE, "data/lerobot_v3")}
    run(cmd, env=env)


def menu_train_server():
    print("\n== 服务器训练 ==")
    server = ask("服务器地址", "user@training.example.org")
    ssh_base = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", server]
    try:
        out = subprocess.run(ssh_base + ["nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader"],
                              capture_output=True, text=True, timeout=15)
        print(out.stdout.strip() or out.stderr.strip())
    except Exception as e:  # noqa: BLE001
        print(f"连不上 {server}（{e!r}）。需要先配免密 SSH：ssh-copy-id {server}"); return
    gpu_ids = ask("选择 GPU 编号（逗号分隔，先看上面哪些空闲）", "")
    if not gpu_ids:
        print("没选 GPU，取消。"); return
    nproc = len(gpu_ids.split(","))

    p = ask_training_common("/data2/umi/outputs", "server", "lerobot/pi05_base", is_remote=True)
    if p is None:
        return
    dataset_name = os.path.basename(p["dataset_root"].rstrip("/"))
    args = build_train_args(p, f"local/{dataset_name}")
    # accelerate 要求 --multi_gpu 至少 2 个进程，1 张卡时不能带这个参数（实测踩过一次）
    multi_gpu_flag = "--multi_gpu " if nproc >= 2 else ""
    remote_cmd = (
        "source ~/miniconda3/etc/profile.d/conda.sh && conda activate lerobot && "
        f"CUDA_VISIBLE_DEVICES={gpu_ids} HF_ENDPOINT=https://hf-mirror.com "
        f"setsid nohup accelerate launch {multi_gpu_flag}--mixed_precision bf16 --num_processes {nproc} "
        f"$(which lerobot-train) {' '.join(args)} "
        f"> /data2/train_{p['name']}.log 2>&1 < /dev/null & echo started; sleep 1; "
        f"tail -5 /data2/train_{p['name']}.log"
    )
    print(f"\n将在 {server} 上后台启动，日志：/data2/train_{p['name']}.log")
    run(ssh_base + [remote_cmd])


# ---------- 主菜单 ----------

def main():
    print("=" * 56)
    print("π0.5 交互式工具：数据转换 / 本地训练 / 服务器训练")
    print(f"pipeline 根目录: {PIPELINE}   (换机器请设 PIPELINE 环境变量)")
    print("=" * 56)
    while True:
        print("\n请选择:\n"
              "  1) 数据转换（HDF5 -> LeRobot v3，绝对关节 / 绝对末端 / 相对末端）\n"
              "  2) 本地训练\n"
              "  3) 服务器训练\n"
              "  q) 退出")
        choice = input("输入选项: ").strip().lower()
        if choice == "q":
            break
        elif choice == "1":
            menu_convert()
        elif choice == "2":
            menu_train_local()
        elif choice == "3":
            menu_train_server()
        else:
            print("无效选项")


if __name__ == "__main__":
    if not os.path.isfile(CONDA_PY):
        print(f"找不到 conda 环境 {CONDA_ENV}（{CONDA_PY}）。换机器用 LEROBOT_CONDA_ENV 环境变量指定实际的环境名。", file=sys.stderr); sys.exit(1)
    main()
