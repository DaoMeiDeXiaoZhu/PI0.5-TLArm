#!/usr/bin/env python
"""Model registry with gated promotion and rollback for the real-robot RL loop.

Every checkpoint that could ever run on the robot is a VERSION (immutable, identified by v000, v001, ...). The registry stores paths and
provenance, not copies. Exactly one version is the CHAMPION (what the robot runs by default); it is just a pointer (`CHAMPION.json`, replaced
atomically), so a rollback is moving the pointer back - no file is ever deleted or modified. All history is in `history.jsonl`.

    registry.py --root R init --checkpoint <production pretrained_model dir>             # creates v000 = champion (no gates: it is the baseline)
    registry.py --root R register --checkpoint <export dir> --parent v000 --round 1 --note "..."   -> v001 (status: candidate)
    registry.py --root R gate v001 --name integrity --passed true --details '{"max_rel_change": 0.02}'     # record a gate result (also done by the gate tools)
    registry.py --root R promote v001 --reason "A/B: P(non-inferior)=0.95"                   # REFUSED unless every required gate passed
    registry.py --root R rollback [v000] --reason "success rate dropped"                     # champion -> previous champion (or the named version)
    registry.py --root R status | history | path champion|vNNN | verify vNNN

Required gates for a promotion (default): integrity, offline, ab   (override with --required; --force skips them but the reason is mandatory and logged).
`verify` re-hashes the checkpoint's model.safetensors against the hash stored at registration: `promote` and `rollback` run it automatically, so a
checkpoint that changed on disk can never become (or stay) champion silently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REQUIRED_DEFAULT = ("integrity", "offline", "ab")


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self.vdir = self.root / "versions"
        self.champion_file = self.root / "CHAMPION.json"
        self.history_file = self.root / "history.jsonl"

    # ---------------------------------------------------------------- storage helpers
    def _write_atomic(self, path: Path, obj: dict) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2))
        os.replace(tmp, path)                                     # atomic on POSIX: readers see the old or the new file, never a half-written one

    def _log(self, event: str, **kw) -> None:
        with open(self.history_file, "a") as f:
            f.write(json.dumps({"time": now(), "event": event, **kw}) + "\n")

    def load(self, version: str) -> dict:
        p = self.vdir / version / "manifest.json"
        if not p.exists():
            sys.exit(f"unknown version {version} (see `status`)")
        return json.loads(p.read_text())

    def save(self, m: dict) -> None:
        self._write_atomic(self.vdir / m["id"] / "manifest.json", m)

    def versions(self) -> list[str]:
        return sorted(p.name for p in self.vdir.glob("v[0-9]*") if (p / "manifest.json").exists()) if self.vdir.exists() else []

    def champion(self) -> str | None:
        return json.loads(self.champion_file.read_text())["version"] if self.champion_file.exists() else None

    def resolve(self, ref: str) -> str:
        if ref == "champion":
            c = self.champion()
            if not c:
                sys.exit("no champion yet (run init)")
            return c
        return ref

    # ---------------------------------------------------------------- commands
    def init(self, checkpoint: str, note: str) -> str:
        if self.versions():
            sys.exit("registry already initialised")
        self.vdir.mkdir(parents=True, exist_ok=True)
        m = self._new_manifest("v000", checkpoint, parent=None, round_=0, note=note or "production baseline")
        m["status"] = "champion"
        m["gates"] = {g: dict(passed=True, details={"baseline": True}, time=now()) for g in REQUIRED_DEFAULT}
        self.save(m)
        self._write_atomic(self.champion_file, dict(version="v000", since=now(), reason="initial baseline"))
        self._log("init", version="v000", checkpoint=str(m["checkpoint"]), sha256=m["model_sha256"])
        return "v000"

    def _new_manifest(self, vid: str, checkpoint: str, parent: str | None, round_: int, note: str) -> dict:
        ck = Path(checkpoint).expanduser().resolve()
        mf = ck / "model.safetensors"
        if not mf.exists() or not (ck / "config.json").exists():
            sys.exit(f"{ck} is not a checkpoint directory (model.safetensors / config.json missing)")
        (self.vdir / vid).mkdir(parents=True, exist_ok=True)
        export_manifest = {}
        if (ck / "export_manifest.json").exists():
            export_manifest = json.loads((ck / "export_manifest.json").read_text())
        return dict(id=vid, checkpoint=str(ck), model_sha256=sha256(mf), size=mf.stat().st_size, parent=parent, round=round_, note=note,
                    created=now(), status="candidate", gates={}, export=export_manifest, decisions=[])

    def register(self, checkpoint: str, parent: str | None, round_: int, note: str) -> str:
        vs = self.versions()
        if not vs:
            sys.exit("run init first")
        parent = self.resolve(parent) if parent else self.champion()
        self.load(parent)
        ck = Path(checkpoint).expanduser().resolve()
        for v in vs:                                               # the same weights must not be registered twice
            m = self.load(v)
            if Path(m["checkpoint"]) == ck:
                sys.exit(f"{ck} is already registered as {v}")
        vid = f"v{int(vs[-1][1:]) + 1:03d}"
        m = self._new_manifest(vid, checkpoint, parent, round_, note)
        for v in vs:
            if self.load(v)["model_sha256"] == m["model_sha256"]:
                sys.exit(f"identical weights (sha256) already registered as {v}")
        self.save(m)
        self._log("register", version=vid, parent=parent, round=round_, checkpoint=m["checkpoint"], sha256=m["model_sha256"], note=note)
        return vid

    def gate(self, version: str, name: str, passed: bool, details: dict) -> None:
        m = self.load(version)
        m["gates"][name] = dict(passed=bool(passed), details=details, time=now())
        self.save(m)
        self._log("gate", version=version, gate=name, passed=bool(passed), details=details)

    def verify(self, version: str) -> None:
        m = self.load(version)
        mf = Path(m["checkpoint"]) / "model.safetensors"
        if not mf.exists():
            sys.exit(f"VERIFY FAILED {version}: {mf} is missing")
        if mf.stat().st_size != m["size"] or sha256(mf) != m["model_sha256"]:
            sys.exit(f"VERIFY FAILED {version}: model.safetensors changed since registration")

    def promote(self, version: str, reason: str, required: tuple[str, ...], force: bool) -> None:
        m = self.load(version)
        cur = self.champion()
        if version == cur:
            sys.exit(f"{version} is already champion")
        self.verify(version)
        missing = [g for g in required if not m["gates"].get(g, {}).get("passed")]
        if missing and not force:
            sys.exit(f"PROMOTION REFUSED for {version}: gates not passed: {missing}  (recorded: { {g: v['passed'] for g, v in m['gates'].items()} })")
        if missing and force and not reason:
            sys.exit("--force needs --reason")
        old = self.load(cur)
        old["status"] = "retired"; self.save(old)
        m["status"] = "champion"; m["decisions"].append(dict(time=now(), action="promote", reason=reason, forced_over=missing if force else []))
        self.save(m)
        self._write_atomic(self.champion_file, dict(version=version, since=now(), reason=reason, previous=cur))
        self._log("promote", version=version, previous=cur, reason=reason, forced_over=missing if force else [])

    def rollback(self, target: str | None, reason: str) -> str:
        if not reason:
            sys.exit("rollback needs --reason")
        cur = self.champion()
        if target is None:                                         # the champion that was replaced by the current one
            target = json.loads(self.champion_file.read_text()).get("previous")
            if not target:
                sys.exit("there is no previous champion to roll back to")
        if target == cur:
            sys.exit(f"{target} is already champion")
        self.verify(target)                                        # never fall back onto a checkpoint that changed on disk
        m = self.load(target)
        if m["status"] == "rejected":
            sys.exit(f"{target} was rejected; pick another version")
        c = self.load(cur); c["status"] = "rolled_back"; c["decisions"].append(dict(time=now(), action="rolled_back", reason=reason)); self.save(c)
        m["status"] = "champion"; m["decisions"].append(dict(time=now(), action="restored", reason=reason)); self.save(m)
        self._write_atomic(self.champion_file, dict(version=target, since=now(), reason=f"ROLLBACK from {cur}: {reason}", previous=cur))
        self._log("rollback", version=target, from_version=cur, reason=reason)
        return target

    def reject(self, version: str, reason: str) -> None:
        if version == self.champion():
            sys.exit("cannot reject the champion (use rollback)")
        m = self.load(version); m["status"] = "rejected"; m["decisions"].append(dict(time=now(), action="reject", reason=reason)); self.save(m)
        self._log("reject", version=version, reason=reason)

    def status(self) -> None:
        cur = self.champion()
        print(f"champion: {cur}   (registry {self.root})")
        print(f"{'id':<6}{'status':<12}{'parent':<7}{'rnd':>4}  {'gates (integrity/offline/ab)':<30}checkpoint")
        for v in self.versions():
            m = self.load(v)
            g = "/".join(("Y" if m["gates"].get(x, {}).get("passed") else ("n" if x in m["gates"] else "-")) for x in REQUIRED_DEFAULT)
            print(f"{v:<6}{m['status'] + (' *' if v == cur else ''):<12}{(m['parent'] or '-'):<7}{m['round']:>4}  {g:<30}{Path(m['checkpoint']).name}  {m['note'][:40]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="registry directory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init"); s.add_argument("--checkpoint", required=True); s.add_argument("--note", default="")
    s = sub.add_parser("register"); s.add_argument("--checkpoint", required=True); s.add_argument("--parent"); s.add_argument("--round", type=int, default=0); s.add_argument("--note", default="")
    s = sub.add_parser("gate"); s.add_argument("version"); s.add_argument("--name", required=True); s.add_argument("--passed", required=True, choices=["true", "false"]); s.add_argument("--details", default="{}")
    s = sub.add_parser("promote"); s.add_argument("version"); s.add_argument("--reason", default=""); s.add_argument("--required", default=",".join(REQUIRED_DEFAULT)); s.add_argument("--force", action="store_true")
    s = sub.add_parser("rollback"); s.add_argument("version", nargs="?"); s.add_argument("--reason", default="")
    s = sub.add_parser("reject"); s.add_argument("version"); s.add_argument("--reason", required=True)
    s = sub.add_parser("verify"); s.add_argument("version")
    s = sub.add_parser("path"); s.add_argument("ref", help="champion or a version id")
    sub.add_parser("status"); sub.add_parser("history")
    a = ap.parse_args()
    r = Registry(a.root)
    if a.cmd == "init":
        print("created", r.init(a.checkpoint, a.note))
    elif a.cmd == "register":
        print("registered", r.register(a.checkpoint, a.parent, a.round, a.note))
    elif a.cmd == "gate":
        r.gate(a.version, a.name, a.passed == "true", json.loads(a.details)); print("recorded")
    elif a.cmd == "promote":
        r.promote(a.version, a.reason, tuple(x for x in a.required.split(",") if x), a.force); print(f"{a.version} is now champion")
    elif a.cmd == "rollback":
        print("champion is now", r.rollback(a.version, a.reason))
    elif a.cmd == "reject":
        r.reject(a.version, a.reason); print("rejected")
    elif a.cmd == "verify":
        r.verify(a.version); print("VERIFY OK")
    elif a.cmd == "path":
        print(json.loads((r.vdir / r.resolve(a.ref) / "manifest.json").read_text())["checkpoint"])
    elif a.cmd == "status":
        r.status()
    elif a.cmd == "history":
        print(r.history_file.read_text() if r.history_file.exists() else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
