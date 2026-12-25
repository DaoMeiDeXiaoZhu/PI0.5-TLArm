"""Run rtc_policy_server.py with optional patches:
   RTC_FULL_JACOBIAN=1       full-Jacobian RTC guidance
   RTC_GRAPH=exact|fast      CUDA-graph the whole inference (see graphed_rtc_server.py)
NOTE: everything is under the __main__ guard because the server spawns a child process (multiprocessing 'spawn'),
which re-imports this file as __mp_main__; running main() there breaks the child (missing --config)."""
import os, sys, importlib


def run():
    script = os.path.abspath(sys.argv[1]); src = os.path.dirname(os.path.dirname(script))
    sys.path[:0] = [src, os.path.dirname(os.path.abspath(__file__))]
    if os.environ.get("RTC_FULL_JACOBIAN") == "1":
        import rtc_full_jacobian; rtc_full_jacobian.apply()
        print("[rtc_server_runner] FULL-Jacobian RTC patch ACTIVE", file=sys.stderr, flush=True)
    else:
        print("[rtc_server_runner] stock (Jacobian-free) RTC", file=sys.stderr, flush=True)
    mod = importlib.import_module("tcb705_dual_sdk_infer.rtc_policy_server")
    g = os.environ.get("RTC_GRAPH", "")
    if g in ("exact", "fast"):
        import graphed_rtc_server; graphed_rtc_server.enable(mod.RtcPolicyServer, g)
        print(f"[rtc_server_runner] CUDA graph mode={g}", file=sys.stderr, flush=True)
    elif g:
        sys.exit(f"RTC_GRAPH must be exact|fast, got {g!r}")
    if "--selftest" in sys.argv:
        print("RTC impl:", sys.modules["lerobot.policies.rtc.modeling_rtc"].__file__, "| server class patched:", g or "no"); sys.exit(0)
    sys.argv = [script] + sys.argv[2:]
    raise SystemExit(mod.main())


if __name__ == "__main__":
    run()
