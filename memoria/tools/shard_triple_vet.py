#!/usr/bin/env python3
"""Triple verification of shard consolidation, on disposable synthetic data.

    python tools/shard_triple_vet.py --scale quick                  # minutes
    python tools/shard_triple_vet.py --scale standard               # default FAISS settings
    python tools/shard_triple_vet.py --scale large --workdir /mnt/hdd/vet

Drives the real CLI, SQLite layer and FAISS; only the embedding model is replaced by
deterministic random vectors. Every step is its own process with HOME and the config and data
directories pointed inside the work folder, so your config and indexes are never opened.
A process that exceeds --max-ram-mib is killed and reported as a failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DIM = 384
MARKER = ".shard-vet"
CRASH_POINTS = ("codebook", "staging", "merge", "publish")
SCALES = {  # records, shards, FAISS_NLIST (4096 is the shipped default and needs >= 159,744 records)
    "quick": (20_000, 5, 64),
    "standard": (200_000, 5, 4096),
    "large": (1_000_000, 10, 4096),
}


# ===================================================================== child process

def _vector(number: int):
    import numpy as np
    v = np.random.default_rng(number).standard_normal(DIM).astype("float32")
    return v / np.linalg.norm(v)


class Embedder:
    model = "shard-vet-synthetic"

    def embed_many_array(self, texts, batch_size=None):
        import numpy as np
        return np.stack([_vector(zlib.crc32(t.encode())) for t in texts])


def _peak_mib():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)
    except ImportError:
        from memclamp.budget import memory_mib
        return memory_mib()[0]


def _die_at(point: str):
    """Abrupt process death (no cleanup handlers) at a chosen step."""
    import faiss
    die = lambda: os._exit(77)
    write, replace, unlink = faiss.write_index, os.replace, Path.unlink
    seen = {"n": 0}

    def on_write(index, path):
        if point == "codebook" and "shared_template" in str(path):
            die()
        if point == "staging" and f"staged{os.sep}" in str(path):
            seen["n"] += 1
            if seen["n"] == 2:
                die()
        if point == "merge" and str(path).endswith("vectors.faiss.tmp"):
            die()
        write(index, path)

    def on_replace(a, b):
        if point == "publish" and str(b).endswith("published.json"):
            die()
        replace(a, b)

    def on_unlink(self, *args, **kwargs):
        if point == "cleanup":
            seen["n"] += 1
            if seen["n"] == 4:
                die()
        unlink(self, *args, **kwargs)

    faiss.write_index, os.replace, Path.unlink = on_write, on_replace, on_unlink
    if point == "invalid-output":
        from retrieval.dataset_shards.index_manager import DatasetShardIndexManager as Manager
        real = Manager._ivf_ids
        shard_rows = int(os.environ["VET_SHARD_ROWS"])

        def wrong_after_merge(index):
            ids = real(index)
            return ids + 1 if len(ids) > shard_rows else ids

        Manager._ivf_ids = staticmethod(wrong_after_merge)


def child(argv) -> int:
    sys.path.insert(0, str(REPO))
    import types

    die_at = os.environ.pop("VET_DIE_AT", None)
    pause = os.environ.pop("VET_PAUSE", None)
    out = os.environ["VET_REPORT"]
    from massingest import backends, cli

    def construct():
        from db.facade import MemoryDB
        system = types.SimpleNamespace(db=MemoryDB(), embedder=Embedder())
        return types.SimpleNamespace(controller=types.SimpleNamespace(system=system))

    backends.construct_memory = construct
    if die_at:
        _die_at(die_at)

    from memclamp.budget import WorkingMemory
    batches, original = [], WorkingMemory.batch_rows
    threads = set()

    def batch_rows(self, *a, **k):
        import faiss
        call = len(batches) + 1
        if pause and call in (2, 3):                      # let the parent move the clamp before this batch
            waiting = Path(f"{pause}.{call}.tmp")
            waiting.write_text(str(self.used()))          # the parent sets the limit relative to this
            os.replace(waiting, f"{pause}.{call}.waiting")
            while not Path(f"{pause}.{call}.go").exists():
                time.sleep(0.05)
        rows = original(self, *a, **k)
        batches.append([self.limit(), rows])
        threads.add(faiss.omp_get_max_threads())
        return rows

    WorkingMemory.batch_rows = batch_rows
    started, code = time.monotonic(), 1
    try:
        code = cli.main(argv)
    finally:
        Path(out).write_text(json.dumps({"peak_mib": _peak_mib(), "seconds": time.monotonic() - started,
                                         "batches": batches, "threads": sorted(threads)}))
    return code


# ===================================================================== parent

class Vet:
    def __init__(self, args):
        self.records, self.shards, self.nlist = SCALES[args.scale]
        self.scale, self.max_ram, self.results, self.measure = args.scale, args.max_ram_mib, [], []
        if args.workdir:
            self.root = Path(args.workdir).resolve()
            if self.root.exists() and any(self.root.iterdir()) and not (self.root / MARKER).exists():
                sys.exit(f"{self.root} is not empty and was not created by this script; choose another --workdir.")
        else:
            self.root = Path(tempfile.mkdtemp(prefix="shard-vet-"))
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / MARKER).touch()

    # -- plumbing --------------------------------------------------------

    def env(self, nlist=None, **settings):
        home = self.root / "home"
        env = {k: v for k, v in os.environ.items() if not k.startswith("MEMORY_")}
        env.update(HOME=str(home), USERPROFILE=str(home), XDG_CONFIG_HOME=str(home / "config"),
                   XDG_DATA_HOME=str(home / "data"), XDG_CACHE_HOME=str(home / "cache"),
                   APPDATA=str(home / "appdata"), LOCALAPPDATA=str(home / "localappdata"),
                   PYTHONUNBUFFERED="1")
        values = {"VECTOR_DIM": DIM, "FAISS_NLIST": nlist or self.nlist, "FAISS_M": 96, "FAISS_NBITS": 8,
                  "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB": 512}
        values.update(settings)
        env.update({f"MEMORY_{k}": str(v).lower() if isinstance(v, bool) else str(v) for k, v in values.items()})
        return env

    def spawn(self, argv, env):
        report = self.root / "child.json"
        report.unlink(missing_ok=True)
        log = open(self.root / "child.log", "w+", encoding="utf-8", errors="replace")
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child", *argv],
                                   env=dict(env, VET_REPORT=str(report)), stdout=log, stderr=subprocess.STDOUT)
        return process, log, report

    def finish(self, process, log, report):
        killed = False
        while process.poll() is None:
            if self.resident(process.pid) > self.max_ram:
                process.kill()
                killed = True
            time.sleep(0.1)
        log.seek(0)
        text = log.read()
        log.close()
        value = json.loads(report.read_text()) if report.is_file() else {}
        if killed or value.get("peak_mib", 0) > self.max_ram:
            self.check("ram", f"stayed under --max-ram-mib {self.max_ram}", False, text[-300:])
        return process.returncode, text, value

    @staticmethod
    def resident(pid):
        try:
            with open(f"/proc/{pid}/status", encoding="ascii") as handle:
                return next(int(l.split()[1]) / 1024 for l in handle if l.startswith("RssAnon"))
        except (OSError, StopIteration):
            try:
                import psutil
                return psutil.Process(pid).memory_info().rss / 2**20
            except Exception:
                return 0.0

    def run(self, name, command, *extra, die_at=None, **settings):
        """Run one CLI command against dataset ``name``."""
        records = settings.pop("records", None) or self.records
        nlist = settings.pop("nlist", None)
        source = self.source(records)
        argv = [command, "--source", str(source), "--cache-dir", str(self.root / "ds" / name)]
        if command == "ingest":
            argv += ["--shard-size", str(records // self.shards), "--no-autoconfig", "--no-default-profile"]
        env = self.env(nlist, **settings)
        if die_at:
            env["VET_DIE_AT"] = die_at
            env["VET_SHARD_ROWS"] = str(records // self.shards)
        return self.finish(*self.spawn(argv + list(extra), env))

    def source(self, records):
        path = self.root / f"source-{records}.tsv"
        if not path.exists():
            with path.open("w", encoding="utf-8") as handle:
                handle.writelines(f"d{i}\tsynthetic record number {i}\n" for i in range(records))
        return path

    def check(self, group, name, ok, detail=""):
        self.results.append({"pass": group, "check": name, "ok": bool(ok), "detail": str(detail)[-400:]})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"\n         {str(detail)[-400:]}"), flush=True)

    def expect(self, group, name, result, code=0):
        self.check(group, name, result[0] == code, f"exit {result[0]}, expected {code}: {result[1][-300:]}")
        return result

    def files(self, name, pattern):
        return sorted((self.root / "ds" / name).rglob(pattern))

    def sources(self, name):
        """Checksums of every Flat source shard (the published index is excluded)."""
        return {p.parent.name: _sha(p) for p in self.files(name, "vectors.faiss") if p.parent.name != "consolidated"}

    def status(self, name, **settings):
        code, text, _ = self.run(name, "shard-status", "--json", **settings)
        return json.JSONDecoder().raw_decode(text[text.index("{"):])[0] if code == 0 else {"error": text}

    def token(self, name, *extra, **settings):
        text = self.run(name, "shard-cleanup", *extra, **settings)[1]
        return text.split("--confirm ")[1].split()[0] if "--confirm " in text else None

    def clone(self, records=None):
        """Datasets cannot be moved (the registry holds absolute paths), so each is ingested."""
        self.counter = getattr(self, "counter", 0) + 1
        return f"d{self.counter}"

    def drop_page_cache(self, name):
        if hasattr(os, "posix_fadvise"):
            os.sync()
            for path in self.files(name, "*"):
                if path.is_file():
                    with path.open("rb") as handle:
                        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def search(self, name, settings, queries=200):
        """Self-query recall@10 and the raw result IDs from the published index."""
        ids_file = self.root / "search.json"
        code = (
            "import sys,json,sqlite3,zlib; sys.path[:0]=[sys.argv[1],sys.argv[1]+'/tools']\n"
            "from shard_triple_vet import _vector\n"
            "from massingest import shards, cli\n"
            "a=cli.build_parser().parse_args(['shard-status','--source',sys.argv[2],'--cache-dir',sys.argv[3]])\n"
            "layout,entry,b=shards._open(a)\n"
            "db=sqlite3.connect(layout.db_path)\n"
            f"total={self.records}\n"
            "found=[]; hits=0\n"
            f"for n in range(0,total,max(1,total//{queries})):\n"
            "    row=db.execute('select memory_id from ingestion_documents where source_id=?',(f'd{n}',)).fetchone()\n"
            "    ids=[int(i) for i in b.manager.search(_vector(zlib.crc32(f'synthetic record number {n}'.encode())),k=10)[0]]\n"
            "    found.append(ids); hits+= row is not None and int(row[0]) in ids\n"
            "json.dump({'recall':hits/len(found),'ids':found},open(sys.argv[4],'w'))\n"
        )
        done = subprocess.run([sys.executable, "-c", code, str(REPO), str(self.source(self.records)),
                               str(self.root / "ds" / name), str(ids_file)],
                              env=self.env(**settings), capture_output=True, text=True)
        if done.returncode:
            return {"recall": 0.0, "ids": [], "error": done.stderr[-400:]}
        return json.loads(ids_file.read_text())

    # -- pass 1 ----------------------------------------------------------

    def functional(self):
        print("\nPASS 1: functional correctness")
        g = "functional"
        self.expect(g, "ingest with consolidation off", self.run("off", "ingest"))
        s = self.status("off")
        self.check(g, "nothing consolidates by itself; it is only recommended",
                   s.get("consolidation") == "recommended" and not self.files("off", "published.json"), s)
        plain = self.search("off", {})
        self.check(g, "unconsolidated shards are searchable (recall@10 >= 0.90)", plain["recall"] >= 0.90,
                   plain.get("error") or plain["recall"])
        before = self.sources("off")
        self.expect(g, "integrity check without consolidation", self.run("off", "verify", "--deep"))
        self.expect(g, "manual consolidation", self.run("off", "shard-consolidate"))
        self.check(g, "manual consolidation left every source byte-identical", self.sources("off") == before and before)
        self.expect(g, "record preservation after consolidation", self.run("off", "verify", "--deep"))

        self.expect(g, "automatic consolidation", self.run("auto", "ingest", SHARD_AUTO_CONSOLIDATION=True,
                                                          SHARD_MMAP=False))
        self.check(g, "automatic consolidation published", self.status("auto").get("consolidation") == "published")

        a = self.search("off", {"SHARD_MMAP": True})
        b = self.search("auto", {"SHARD_MMAP": False})
        self.check(g, f"mmap on and off return identical results ({len(a['ids'])} queries)",
                   a["ids"] and a["ids"] == b["ids"], a.get("error") or b.get("error") or "results differ")
        self.measure.append({"measure": "self-query recall@10", "value": a["recall"]})
        self.check(g, "search finds the queried record (recall@10 >= 0.90)", a["recall"] >= 0.90, a)

        self.expect(g, "consolidation refused when disabled",
                    self.run("disabled", "ingest", "--consolidate", SHARD_MANUAL_CONSOLIDATION=False), 2)
        hub = subprocess.run(
            [sys.executable, "-c",
             "import sys,os,json; sys.path.insert(0,sys.argv[1])\n"
             "from hub import shards; from hub.configview import ConfigService\n"
             "c=ConfigService(sys.argv[1], environ=dict(os.environ))\n"
             "print(json.dumps(shards.status(c,{'source':sys.argv[2],'cache_dir':sys.argv[3]})))",
             str(REPO), str(self.source(self.records)), str(self.root / "ds" / "off")],
            env=self.env(), capture_output=True, text=True)
        try:
            shown = json.loads(hub.stdout.strip().splitlines()[-1])["status"]
        except (ValueError, KeyError, IndexError):
            shown = {}
        cli_view = self.status("off")
        keys = ("consolidation", "shards", "sources_retained", "eligible_for_cleanup", "deletion_enabled",
                "memory_clamp_mib", "mmap_enabled")
        self.check(g, "hub status matches the command line",
                   shown and all(shown.get(k) == cli_view.get(k) for k in keys), hub.stdout[-300:] + hub.stderr[-300:])
        self.settings_persistence(g)
        self.cleanup_controls(g)

    def settings_persistence(self, g):
        code = ("import sys; sys.path.insert(0,sys.argv[1])\n"
                "from hub import shards; from hub.configview import ConfigService\n"
                "shards.save_settings(ConfigService(sys.argv[1]),{'SHARD_MEMORY_CLAMP_MIB':1234,'SHARD_MMAP':False})\n")
        read = ("import sys; sys.path.insert(0,sys.argv[1])\nfrom cache.config import settings as s\n"
                "print(s.SHARD_MEMORY_CLAMP_MIB, s.SHARD_MMAP, s.SHARD_DELETION_ENABLED)\n")
        env = {k: v for k, v in self.env().items() if not k.startswith("MEMORY_")}

        def python(script, extra):
            return subprocess.run([sys.executable, "-c", script, str(REPO)], env=dict(env, **extra),
                                  capture_output=True, text=True)

        saved = python(code, {})
        again = python(read, {})
        over = python(read, {"MEMORY_SHARD_MEMORY_CLAMP_MIB": "999"})
        self.check(g, "a saved setting survives into a new process",
                   again.stdout.split() == ["1234", "False", "False"], saved.stderr + again.stdout + again.stderr)
        self.check(g, "an environment override wins over the saved value", over.stdout.split()[:1] == ["999"],
                   over.stdout + over.stderr)
        for path in (self.root / "home").rglob("config.toml*"):
            path.unlink()

    def cleanup_controls(self, g):
        for deletion, automatic, confirm in [(d, a, c) for d in (0, 1) for a in (0, 1) for c in (0, 1)]:
            name = f"ctl{deletion}{automatic}{confirm}"
            settings = dict(SHARD_DELETION_ENABLED=bool(deletion), SHARD_AUTO_CLEANUP=bool(automatic),
                            SHARD_CLEANUP_CONFIRMATION=bool(confirm), nlist=16, records=2000)
            code = self.run(name, "ingest", "--consolidate", **settings)[0]
            removed = bool(deletion and automatic and not confirm)
            journals, flats = self.files(name, "embeddings.journal"), self.sources(name)
            self.check(g, f"deletion={deletion} auto={automatic} confirm={confirm}: "
                          f"{'redundant files removed' if removed else 'everything kept'}, sources kept",
                       code == 0 and len(flats) == self.shards and bool(journals) != removed,
                       f"exit {code}, {len(journals)} journals, {len(flats)} sources")
            shutil.rmtree(self.root / "ds" / name, ignore_errors=True)

    # -- pass 2 ----------------------------------------------------------

    def resources(self):
        print("\nPASS 2: resource management")
        g = "resources"
        for mmap in (True, False):
            name = f"mmap{int(mmap)}"
            self.run(name, "ingest")
            self.drop_page_cache(name)
            code, text, value = self.run(name, "shard-consolidate", SHARD_MMAP=mmap)
            report = self.status(name, SHARD_MMAP=mmap).get("last_memory_report") or {}
            flat = [v for k, v in report.get("load_modes", {}).items() if k.startswith("flat source")]
            self.check(g, f"consolidate with mmap={mmap}", code == 0, text[-300:])
            self.check(g, f"mmap={mmap}: stayed within the clamp, no overruns",
                       report.get("budget_overruns") == 0 and report.get("peak_working_mib", 1e9) <= report.get("clamp_mib", 0),
                       report)
            self.check(g, f"mmap={mmap}: batches bounded at 8192 rows",
                       value.get("batches") and all(0 < r <= 8192 for _, r in value["batches"]), value.get("batches"))
            if sys.platform.startswith("linux"):
                self.check(g, f"mmap={mmap}: sources were {'mapped' if mmap else 'read into memory'}",
                           flat and all((m == "mmap") == mmap for m in flat), flat)
            self.measure.append({"measure": f"consolidate, mmap={mmap}", "process_peak_mib": value.get("peak_mib"),
                                 **{k: report.get(k) for k in ("peak_working_mib", "peak_file_backed_mib",
                                                               "budget_overruns", "seconds", "major_faults",
                                                               "disk_read_bytes", "disk_write_bytes")}})

        self.run("tight", "ingest")
        before = self.sources("tight")
        result = self.run("tight", "shard-consolidate", SHARD_MEMORY_CLAMP_MIB=1, SHARD_MEMORY_CLAMP_MIN_MIB=1)
        self.check(g, "a clamp that cannot be met stops the work and says so",
                   result[0] != 0 and "clamp is" in result[1], result[1][-300:])
        self.check(g, "the refusal lost nothing", self.sources("tight") == before and before)
        self.expect(g, "the same dataset completes once the clamp allows",
                    self.run("tight", "shard-consolidate"))

        self.moving_clamp(g)
        for name in ("tight", "mmap0"):
            shutil.rmtree(self.root / "ds" / name, ignore_errors=True)

    def scaling(self):
        print("\nPASS 2 (continued): workers and progressively larger workloads")
        g = "resources"
        for limit, expected in ((0, [4]), (1, [1])):
            name = f"threads{limit}"
            self.run(name, "ingest")
            os.environ["OMP_NUM_THREADS"] = "4"
            try:
                code, text, value = self.run(name, "shard-consolidate", SHARD_CONSOLIDATION_THREADS=limit)
            finally:
                del os.environ["OMP_NUM_THREADS"]
            self.check(g, f"SHARD_CONSOLIDATION_THREADS={limit} with 4 threads available: {expected[0]} used",
                       code == 0 and value.get("threads") == expected, value.get("threads") or text[-300:])
            shutil.rmtree(self.root / "ds" / name, ignore_errors=True)

        print("  progressively larger workloads:")
        for fraction in (4, 2, 1):
            records = self.records // fraction
            name = f"size{fraction}"
            nlist = min(self.nlist, records // 40)
            self.run(name, "ingest", records=records, nlist=nlist)
            self.drop_page_cache(name)
            code, text, value = self.run(name, "shard-consolidate", records=records, nlist=nlist)
            self.check(g, f"{records:,} records consolidate", code == 0, text[-300:])
            self.measure.append({"measure": f"{records:,} records", "process_peak_mib": value.get("peak_mib"),
                                 "seconds": value.get("seconds")})
            shutil.rmtree(self.root / "ds" / name, ignore_errors=True)

    def moving_clamp(self, g):
        """A second process runs the real ``shard-clamp`` while consolidation is between batches."""
        name = "moving"
        self.run(name, "ingest", nlist=64)
        flag = str(self.root / "pause")
        for path in self.root.glob("pause.*"):
            path.unlink()
        argv = ["shard-consolidate", "--source", str(self.source(self.records)),
                "--cache-dir", str(self.root / "ds" / name)]
        env = self.env(64, SHARD_MEMORY_CLAMP_MIN_MIB=1)
        process, log, report = self.spawn(argv, dict(env, VET_PAUSE=flag))
        codes, running = [], ""
        for batch in (2, 3):
            while process.poll() is None and not Path(f"{flag}.{batch}.waiting").exists():
                time.sleep(0.05)
            waiting = Path(f"{flag}.{batch}.waiting")
            used = float(waiting.read_text()) if waiting.exists() else 0.0
            # Lower to just above what is already in use (a smaller batch must still fit), then restore.
            mib = int(used) + 24 if batch == 2 else 4096
            codes.append(subprocess.run([sys.executable, "-m", "massingest", "shard-clamp", *argv[1:],
                                         "--set", str(mib)], cwd=REPO, env=env, capture_output=True).returncode)
            if batch == 2:
                running = self.status(name, SHARD_MEMORY_CLAMP_MIN_MIB=1).get("consolidation", "")
            Path(f"{flag}.{batch}.go").touch()
        code, text, value = self.finish(process, log, report)
        batches = value.get("batches", [])
        ok = codes == [0, 0] and code == 0 and len(batches) >= 3
        detail = f"[limit, rows] {batches[:6]} {text[-200:]}"
        self.check(g, "clamp lowered by another process shrinks the following batches",
                   ok and batches[1][0] < batches[0][0] and batches[1][1] < batches[0][1], detail)
        self.check(g, "clamp raised again allows larger batches",
                   ok and batches[2][0] > batches[1][0] and batches[2][1] > batches[1][1], detail)
        self.check(g, "status reports running while consolidation is under way", running.startswith("running"), running)
        shutil.rmtree(self.root / "ds" / name, ignore_errors=True)

    # -- pass 3 ----------------------------------------------------------

    def safety(self):
        print("\nPASS 3: operational safety")
        g = "safety"
        for point in CRASH_POINTS:
            name = f"die-{point}"
            self.run(name, "ingest")
            before = self.sources(name)
            code = self.run(name, "shard-consolidate", die_at=point)[0]
            self.check(g, f"process killed during {point}: sources intact",
                       code == 77 and self.sources(name) == before and before, f"exit {code}")
            self.expect(g, f"  integrity holds after the {point} kill", self.run(name, "verify", "--deep"))
            if point == "merge":
                state = self.status(name).get("consolidation", "")
                self.check(g, "  status reports the unfinished run as paused", state.startswith("paused"), state)
            self.expect(g, f"  consolidation resumes after the {point} kill", self.run(name, "shard-consolidate"))
            shutil.rmtree(self.root / "ds" / name, ignore_errors=True)


    def recovery(self):
        print("\nPASS 3 (continued): interrupted ingestion and damaged intermediate output")
        g = "safety"
        code = self.run("die-ingest", "ingest", "--consolidate", die_at="staging")[0]
        self.check(g, "process killed during a consolidating ingest", code == 77, f"exit {code}")
        self.expect(g, "  the ingest resumes and consolidates", self.run("die-ingest", "ingest", "--consolidate"))
        self.expect(g, "  integrity holds after the resume", self.run("die-ingest", "verify", "--deep"))

        self.run("invalid", "ingest")
        before = self.sources("invalid")
        code, text, _ = self.run("invalid", "shard-consolidate", die_at="invalid-output",
                                 SHARD_DELETION_ENABLED=True, SHARD_AUTO_CLEANUP=True,
                                 SHARD_CLEANUP_CONFIRMATION=False)
        self.check(g, "output that fails validation is not published",
                   code != 0 and "validation" in text and not self.files("invalid", "published.json"), text[-300:])
        self.check(g, "  sources survive it even with automatic cleanup allowed",
                   self.sources("invalid") == before and before)
        self.expect(g, "  a later good run succeeds", self.run("invalid", "shard-consolidate"))

        self.run("bad-stage", "ingest")
        before = self.sources("bad-stage")
        self.run("bad-stage", "shard-consolidate", die_at="merge")
        staged = [p for p in self.files("bad-stage", "*.faiss") if p.parent.name == "staged"]
        self.check(g, "staged output exists to damage", staged, "none found")
        if staged:
            with staged[0].open("r+b") as handle:
                handle.truncate(staged[0].stat().st_size // 2)
        self.expect(g, "consolidation recovers from a truncated staged file",
                    self.run("bad-stage", "shard-consolidate"))
        self.check(g, "  sources untouched", self.sources("bad-stage") == before and before)
        self.expect(g, "  integrity holds", self.run("bad-stage", "verify", "--deep"))

    def deletion(self):
        print("\nPASS 3 (continued): validation, authorisation and deletion")
        g = "safety"
        name = "safe"
        self.run(name, "ingest", "--consolidate")
        everything = self.files(name, "*.faiss") + self.files(name, "embeddings.journal")
        _, text, _ = self.run(name, "shard-cleanup", "--include-sources", "--yes")
        self.check(g, "deletion disabled: preview only, nothing removed",
                   "Preview only" in text and all(p.exists() for p in everything), text[-300:])

        on = {"SHARD_DELETION_ENABLED": True}
        _, text, _ = self.run(name, "shard-cleanup", **on)
        self.check(g, "cleanup disabled by default: a preview alone removes nothing",
                   "Nothing removed" in text and all(p.exists() for p in everything), text[-300:])
        self.expect(g, "a wrong confirmation token is rejected",
                    self.run(name, "shard-cleanup", "--confirm", "0" * 12, **on), 1)

        published = self.files(name, "vectors.ivfdata")[0]
        with published.open("r+b") as handle:
            first = handle.read(1)
            handle.seek(0)
            handle.write(bytes([first[0] ^ 0xFF]))
        _, text, _ = self.run(name, "shard-cleanup", "--include-sources", **on)
        self.check(g, "failed validation (damaged published index) blocks source removal",
                   "no verified published index" in text and " source " not in text, text[-300:])
        published.open("r+b").write(first)

        manifest = self.files(name, "manifest.json")
        manifest = next(m for m in manifest if m.parent.name.startswith("shard"))
        original = manifest.read_text()
        value = json.loads(original)
        value["record_count"] -= 1
        manifest.write_text(json.dumps(value))
        _, text, _ = self.run(name, "shard-cleanup", "--include-sources", **on)
        self.check(g, "catalog/manifest disagreement keeps that shard's files", "disagree" in text, text[-300:])
        manifest.write_text(original)

        token = self.token(name, "--include-sources", **on)
        code = self.run(name, "shard-cleanup", "--include-sources", "--confirm", token or "none",
                        die_at="cleanup", **on)[0]
        self.check(g, "process killed during cleanup", code == 77, f"exit {code}")
        self.expect(g, "  integrity holds after the interrupted cleanup", self.run(name, "verify", "--deep"))
        token = self.token(name, "--include-sources", **on)
        self.expect(g, "explicitly authorised deletion finishes",
                    self.run(name, "shard-cleanup", "--include-sources", "--confirm", token or "none", **on))
        self.check(g, "sources removed, published index kept",
                   not self.sources(name) and self.files(name, "published.json"))
        self.check(g, "deletions are recorded", self.files(name, "deletions.jsonl")
                   and '"event": "deleted"' in self.files(name, "deletions.jsonl")[0].read_text())
        self.expect(g, "catalog and records verify after deletion", self.run(name, "verify", "--deep"))
        self.expect(g, "re-running ingest afterwards still succeeds", self.run(name, "ingest", "--consolidate"))

    # -- report ----------------------------------------------------------

    def report(self) -> int:
        failed = [r for r in self.results if not r["ok"]]
        print("\nMeasurements:")
        for row in self.measure:
            print("  " + json.dumps(row))
        out = self.root / "report.json"
        out.write_text(json.dumps({"scale": self.scale, "platform": sys.platform, "checks": self.results,
                                   "measurements": self.measure}, indent=2))
        print(f"\n{len(self.results) - len(failed)} passed, {len(failed)} failed. Report: {out}")
        return 1 if failed else 0


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--child"]:
        return child(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scale", choices=list(SCALES), default="quick")
    parser.add_argument("--workdir", help="Empty folder for the disposable data (put it on the HDD to test the HDD)")
    parser.add_argument("--max-ram-mib", type=int, default=8192, help="Fail if any step uses more (default 8192)")
    parser.add_argument("--only", choices=("functional", "resources", "scaling", "safety", "recovery", "deletion"))
    parser.add_argument("--keep", action="store_true", help="Keep the disposable data afterwards")
    args = parser.parse_args(argv)
    vet = Vet(args)
    need = SCALES[args.scale][0] * 4 * 4000 + 2**30          # several copies of ~4 KB per record
    free = shutil.disk_usage(vet.root).free
    if free < need:
        sys.exit(f"Need about {need / 1e9:.0f} GB free in {vet.root}, found {free / 1e9:.0f} GB.")
    print(f"scale={args.scale}: {vet.records:,} records x {DIM} dims, work folder {vet.root}, RAM limit "
          f"{args.max_ram_mib} MiB")
    started = time.monotonic()
    try:
        for name in ("functional", "resources", "scaling", "safety", "recovery", "deletion"):
            if args.only in (None, name):
                try:
                    getattr(vet, name)()
                except Exception as exc:                    # report it, do not lose the other passes
                    vet.check(name, "pass ran to completion", False, repr(exc))
        code = vet.report()
        print(f"Total time {time.monotonic() - started:.0f}s")
        return code
    finally:
        if not args.keep:
            shutil.rmtree(vet.root / "ds", ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
