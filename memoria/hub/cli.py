"""``python -m hub`` -- the same engine as the GUI, as a script.

    python -m hub serve                       # open the control center (127.0.0.1:5100)
    python -m hub list                        # adapters and what they take
    python -m hub detect /data/some/dataset   # which adapter fits this path?
    python -m hub run massingest --set source=/data/corpus.jsonl.gz
    python -m hub run longmemeval --set dataset=longmemeval_s_cleaned.json --dry-run
    python -m hub export massingest --set source=... --shell bash > run_ingest.sh
    python -m hub config show --changed       # effective settings (add --profile NAME)
    python -m hub config profiles
    python -m hub results compare old.json new.json
    python -m hub doctor                      # environment + settings preflight

``run`` executes exactly the command the GUI would, inheriting your terminal, so
Ctrl-C reaches the adapter (which checkpoints and exits resumably).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import signal
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import registry
from . import results as _results
from . import system as _system
from .configview import ConfigError, ConfigService
from .launch import plan_launch
from .presets import PresetStore
from .scripts import SHELLS, export_script
from .state import hub_home

REPO_ROOT = Path(__file__).resolve().parent.parent


def _kv(items: Optional[Sequence[str]], what: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--{what} expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value
    return out


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("adapter", nargs="?", help="adapter id (see `list`)")
    p.add_argument("--preset", help="start from a saved or built-in preset")
    p.add_argument("--set", action="append", metavar="FIELD=VALUE", help="adapter option (repeatable)")
    p.add_argument("--profile", action="append", metavar="NAME", help="settings profile (repeatable)")
    p.add_argument("--no-profile", action="store_true", help="use no settings profile at all")
    p.add_argument("--override", action="append", metavar="SETTING=VALUE", help="per-run setting override (MEMORY_<SETTING>)")


def _plan_from_args(args, config: ConfigService):
    values: Dict[str, Any] = {}
    profiles = None
    overrides: Dict[str, Any] = {}
    adapter = args.adapter
    if args.preset:
        preset = PresetStore(hub_home()).get(args.preset)
        adapter = adapter or preset["adapter"]
        values.update(preset.get("values") or {})
        profiles = preset.get("profiles")
        overrides.update(preset.get("overrides") or {})
    if not adapter:
        raise SystemExit("an adapter id (or --preset) is required; try `python -m hub list`")
    values.update(_kv(args.set, "set"))
    if args.no_profile:
        profiles = []
    elif args.profile:
        profiles = list(args.profile)
    overrides.update(_kv(args.override, "override"))
    return plan_launch(adapter, values, repo_root=REPO_ROOT, config=config, profiles=profiles, overrides=overrides)


def _print_plan(plan, out=None) -> None:
    out = out or sys.stderr          # resolved at call time so redirection/capture works
    print(f"[hub] {plan.title}", file=out)
    if plan.profiles is not None:
        print(f"[hub] settings profiles: {','.join(plan.profiles) or '(none)'}  ({plan.profile_reason})", file=out)
    for key, value in sorted(plan.env.items()):
        print(f"[hub] env {key}={value}", file=out)
    for w in plan.warnings:
        print(f"[hub] {w['level'].upper()}: {w.get('setting', '')} {w['message']}", file=out)
    for e in plan.errors:
        print(f"[hub] ERROR: {e}", file=out)
    print(f"[hub] $ {plan.shell_line(sys.executable)}", file=out)


def cmd_list(args, config) -> int:
    for spec in registry.REGISTRY.values():
        print(f"{spec.id:<20} [{spec.category}] {spec.title}")
        if args.verbose:
            print(f"    {spec.summary}")
            print(f"    input: {spec.dataset_help}")
            for f in spec.fields:
                if f.dataset_input or f.required:
                    print(f"    --set {f.key}=...   ({f.kind}{', required' if f.required else ''}) {f.label}")
    return 0


def cmd_detect(args, config) -> int:
    info = registry.detect_dataset(args.path)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    if not info["exists"]:
        print(f"{args.path}: not found", file=sys.stderr)
        return 2
    print(f"{info['path']} ({info['kind']})")
    for c in info["candidates"]:
        print(f"  {c['confidence']:.2f}  {c['adapter']:<20} {c['reason']}")
    if info["autofill"]:
        values = " ".join(f"--set {k}={v}" for k, v in info["autofill"]["values"].items())
        print(f"suggested: python -m hub run {info['autofill']['adapter']} {values}")
    return 0 if info["candidates"] else 1


def cmd_run(args, config) -> int:
    plan = _plan_from_args(args, config)
    _print_plan(plan)
    if not plan.ok:
        return 2
    if args.dry_run:
        return 0
    env = dict(os.environ)
    env.update(plan.env)
    env["PYTHONUNBUFFERED"] = "1"
    try:
        return subprocess.call(plan.command, cwd=plan.cwd, env=env)
    except KeyboardInterrupt:
        return 130


def cmd_export(args, config) -> int:
    plan = _plan_from_args(args, config)
    if plan.errors:
        _print_plan(plan)
        return 2
    sys.stdout.write(export_script(plan, args.shell))
    return 0


def cmd_config(args, config) -> int:
    if args.config_cmd == "profiles":
        for p in config.profiles():
            flag = " (!)" if p.problems else ""
            print(f"{p.name:<24}{len(p.settings):>4} settings{flag}  {p.description}")
            for problem in p.problems:
                print(f"    problem: {problem}")
        return 0
    if args.config_cmd == "diff":
        for row in config.profile_diff(args.name):
            mark = "*" if row["changed"] else " "
            print(f"{mark} {row['name']:<36} default={row['default']!r:<18} profile={row['profile_value']!r}")
        return 0
    profiles = [] if args.no_profile else (args.profile or None)
    eff = config.effective(profiles=profiles, overrides=_kv(args.override, "override"))
    rows = [e for e in eff if (e.changed or not args.changed) and (not args.grep or args.grep.lower() in e.name.lower())]
    if args.json:
        print(json.dumps([e.as_dict() for e in rows], indent=2, default=str))
        return 0
    for e in rows:
        print(f"{e.name:<42} {e.value!r:<30} [{e.source}]")
    print(f"-- {len(rows)} of {len(eff)} settings; profiles in effect: {config.selected_profiles(profiles) or 'none'}", file=sys.stderr)
    return 0


def cmd_results(args, config) -> int:
    if args.results_cmd == "list":
        patterns: List[str] = []
        for spec in registry.REGISTRY.values():
            patterns += list(spec.result_globs)
        for row in _results.discover(REPO_ROOT, patterns, extra_dirs=args.dir or []):
            print(f"{row['path']}  ({row['size'] / 1e6:.2f} MB)")
        return 0
    if args.results_cmd == "show":
        s = _results.summarize(args.path)
        print(f"{s['name']}  kind={s['kind']}")
        for k, v in s["headline"].items():
            print(f"  {k:<40} {v}")
        return 0
    diff = _results.compare(args.a, args.b, tolerance=args.tolerance)
    for r in diff["rows"]:
        arrow = "  REGRESSED" if r["regressed"] else ""
        print(f"{r['metric']:<40} {r['a']!s:>12} -> {r['b']!s:>12}  delta={r['delta']}{arrow}")
    return 1 if diff["regressions"] else 0


def cmd_clamp(args, config) -> int:
    import types

    import memclamp

    profiles = [] if args.no_profile else (args.profile or None)
    eff = config.effective_map(profiles=profiles, overrides=_kv(args.override, "override"))
    clamp = memclamp.MemoryClamp(memclamp.policy_from_settings(types.SimpleNamespace(**eff)), adapter=args.adapter)
    st = clamp.status()
    if args.json:
        print(json.dumps(st, indent=2, default=str))
        return 0
    avail = "unconstrained" if st["unconstrained"] else ("unknown" if st["available_mib"] is None else f"{st['available_mib']:.0f} MiB")
    print(f"strategy      : {st['strategy']} - {st['strategy_description']}")
    print(f"active        : {st['active']} | reserve {st['reserve_mib']} MiB | on_low={st['policy']['on_low']} | trim={st['policy']['trim_after_release']}")
    print(f"available now : {avail}{'  ** BELOW RESERVE **' if st['below_reserve'] else ''}")
    print(f"process RSS   : {st['process_rss_mib']:.0f} MiB" if st["process_rss_mib"] else "process RSS   : unknown")
    return 1 if st["below_reserve"] else 0


def cmd_doctor(args, config) -> int:
    info = _system.system_info(REPO_ROOT, hub_home())
    print(f"Python {info['python']} on {info['platform']} | {info['cpus']} CPUs | "
          f"RAM {info['memory_available_mb']}/{info['memory_total_mb']} MB available")
    missing = [k for k, ok in info["dependencies"].items() if not ok]
    print("Dependencies: " + ", ".join(f"{k}={'ok' if v else 'MISSING'}" for k, v in info["dependencies"].items()))
    problems = 0
    for p in config.profiles():
        for problem in p.problems:
            problems += 1
            print(f"profile {p.name}: {problem}")
    eff = config.effective_map(profiles=None)
    for issue in config.preflight(eff):
        print(f"{issue['level'].upper()}: {issue['setting']}: {issue['message']}")
        problems += issue["level"] == "error"
    for d in info["disk"]:
        print(f"disk {d['path']}: {d['free_gb']} GB free")
    print("OK" if not problems else f"{problems} problem(s)")
    return 1 if problems else 0


def cmd_tenant(args, config) -> int:
    from . import tenants

    store = tenants.TenantStore(args.home or hub_home(), REPO_ROOT)
    try:
        if args.action == "list":
            for t in store.list():
                busy = "  (port in use)" if tenants.port_in_use(t["gui_port"]) else ""
                print(f"{t['name']:<32} {t['url']}{busy}  {t['folder']}")
            return 0
        if args.action == "create":
            t = store.create(args.name, args.gui_port, args.dist_port, os.environ.get("MEMORIA_TENANT_DIST_TOKEN", ""),
                             require_key=args.api_key)
            print(f"created {t['name']}: GUI port {t['gui_port']}, data in {t['folder']}")
            if t.get("api_key"):
                print(f"API key (enter it in the tenant's GUI): {t['api_key']}")
            return 0
        if args.action == "delete":
            store.delete(args.name, args.confirm or "")
            print(f"deleted {args.name} and its data")
            return 0
        tenant = store.get(args.name)
        if args.action == "env":
            for key, value in store.env(args.name).items():
                print(f"{key}={value}")
            return 0
        if args.action == "gui":
            command = tenants.gui_command(tenant)
            print(f"[tenant {args.name}] GUI on {tenant['url']} (Ctrl-C to stop)", flush=True)
        else:                                                   # run
            command = list(args.argv[1:] if args.argv[:1] == ["--"] else args.argv)
            if not command:
                print("error: nothing to run; use: hub tenant run NAME -- <command>", file=sys.stderr)
                return 2
            if command[0] in ("python", "python3"):
                command[0] = sys.executable
        try:
            return subprocess.call(command, cwd=tenant["folder"], env=store.process_env(args.name))
        except KeyboardInterrupt:
            return 130
        except FileNotFoundError:
            print(f"error: command not found: {command[0]}", file=sys.stderr)
            return 127
    except (tenants.TenantError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def cmd_serve(args, config) -> int:
    from .server import HubApp, serve

    token = args.token or os.environ.get("MEMORIA_HUB_TOKEN")
    roots = [Path(r).expanduser() for r in (args.root or [])] or None
    app = HubApp(REPO_ROOT, home=args.home, token=token, roots=roots, max_concurrent=args.max_jobs)
    httpd = serve(app, args.host, args.port)
    shown = f"[{args.host.strip('[]')}]" if ":" in args.host else args.host
    url = f"http://{shown}:{args.port}/"                 # the token is never part of a URL or of the output
    print(f"[hub] Memoria Hub on {url}")
    if token:
        print("[hub] the page will ask for the token (--token / MEMORIA_HUB_TOKEN)")
    print(f"[hub] state: {app.home}")
    if args.open:
        import webbrowser
        webbrowser.open(url)
    def _terminate(*_):                     # so tenant GUIs stop with the Hub on SIGTERM too
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _terminate)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[hub] shutting down (running jobs keep running)")
    finally:
        app.guis.stop_all()
        httpd.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hub", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="start the control center")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5100)
    s.add_argument("--token", default=None)
    s.add_argument("--root", action="append", help="folder the hub may browse (repeatable)")
    s.add_argument("--home", default=None, help="hub state directory")
    s.add_argument("--max-jobs", type=int, default=2)
    s.add_argument("--open", action="store_true", help="open a browser")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("tenant", help="separate Memoria instances, one per tenant")
    s.add_argument("--home", default=None, help="hub state directory (same as for serve)")
    actions = s.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    for name in ("create", "delete", "env", "gui", "run"):
        a = actions.add_parser(name)
        a.add_argument("name")
        if name == "create":
            a.add_argument("--gui-port", type=int, default=None)
            a.add_argument("--dist-port", type=int, default=None,
                           help="own coordinator port (default: the shared DIST_BIND_PORT)")
            a.add_argument("--api-key", action="store_true", help="generate a key this tenant's GUI requires")
        if name == "delete":
            a.add_argument("--confirm", default=None, help="repeat the tenant name")
        if name == "run":
            a.add_argument("argv", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_tenant)

    s = sub.add_parser("list", help="list adapters")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("detect", help="which adapter fits a file or folder?")
    s.add_argument("path")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_detect)

    for name, fn, helptext in (("run", cmd_run, "run an adapter (same command the GUI runs)"),
                               ("export", cmd_export, "print a standalone script for a run")):
        s = sub.add_parser(name, help=helptext)
        _add_run_args(s)
        if name == "run":
            s.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
        else:
            s.add_argument("--shell", choices=SHELLS, default="bash")
        s.set_defaults(fn=fn)

    s = sub.add_parser("config", help="inspect settings and profiles")
    cs = s.add_subparsers(dest="config_cmd", required=True)
    show = cs.add_parser("show")
    show.add_argument("--profile", action="append")
    show.add_argument("--no-profile", action="store_true")
    show.add_argument("--override", action="append")
    show.add_argument("--changed", action="store_true", help="only settings that differ from the defaults")
    show.add_argument("--grep", default=None)
    show.add_argument("--json", action="store_true")
    cs.add_parser("profiles")
    diff = cs.add_parser("diff")
    diff.add_argument("name")
    s.set_defaults(fn=cmd_config)

    s = sub.add_parser("results", help="browse and compare result files")
    rs = s.add_subparsers(dest="results_cmd", required=True)
    rl = rs.add_parser("list")
    rl.add_argument("--dir", action="append")
    rshow = rs.add_parser("show")
    rshow.add_argument("path")
    rc = rs.add_parser("compare")
    rc.add_argument("a")
    rc.add_argument("b")
    rc.add_argument("--tolerance", type=float, default=0.0)
    s.set_defaults(fn=cmd_results)

    s = sub.add_parser("clamp", help="show the memory clamp this run would use (and live memory)")
    s.add_argument("--profile", action="append")
    s.add_argument("--no-profile", action="store_true")
    s.add_argument("--override", action="append")
    s.add_argument("--adapter", default=None, help="apply MEMCLAMP_ADAPTER_OVERRIDES for this adapter")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_clamp)

    s = sub.add_parser("doctor", help="environment and settings preflight")
    s.set_defaults(fn=cmd_doctor)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = ConfigService(REPO_ROOT)
    try:
        return args.fn(args, config)
    except (ConfigError, KeyError, ValueError, FileNotFoundError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"[hub] {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
