"""Single-threaded helper for test_consolidation_crash_points (forking a threaded pytest can deadlock).

usage: _consolidation_crash_driver.py SHARD_ROOT TOTAL SHARD_SIZE DIM FINGERPRINT
Prints ``OK <kill points>``; anything else is a failure.
"""
import hashlib
import os
import shutil
import sys

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KILLED = 77


def main(root, total, shard_size, dim, fingerprint):
    import faiss

    faiss.omp_set_num_threads(1)
    from cache.config import settings
    for name, value in {"FAISS_NLIST": 2, "FAISS_M": 2, "FAISS_NBITS": 4, "FAISS_NPROBE": 2,
                        "DATASET_SHARD_MERGE_MEMORY_RESERVE_MIB": 0, "MEMCLAMP_RESERVE_MIB": 0}.items():
        setattr(settings, name, value)
    from retrieval.dataset_shards.backend import DatasetShardBackend

    def backend():
        return DatasetShardBackend(root, "mass_ds", shard_size, dim, fingerprint,
                                   expected_total_count=total, enable_consolidation=True)

    first = backend()
    out = first.manager._consolidation_root()

    def ids():
        return first.manager._ivf_ids_digest(faiss.read_index(str(out / "vectors.faiss")))

    def sources():
        return {m["shard_id"]: hashlib.sha256(
            (first.catalog._shard_path(m["shard_id"]) / first.manager.index_filename).read_bytes()).hexdigest()
            for m in first.catalog.list_shards()}

    wanted, kept = ids(), sources()
    for step in range(1, 200):
        for item in out.iterdir():          # the codebook is trained before ingestion and stays
            if not item.name.startswith("shared_template"):
                shutil.rmtree(item) if item.is_dir() else item.unlink()
        pid = os.fork()
        if not pid:                         # child: die, with no cleanup, just before filesystem step ``step``
            count = [0]

            def guarded(real):
                def call(*args, **kwargs):
                    count[0] += 1
                    if count[0] == step:
                        os._exit(KILLED)
                    return real(*args, **kwargs)
                return call

            try:
                os.replace, os.unlink, os.fsync = guarded(os.replace), guarded(os.unlink), guarded(os.fsync)
                backend().manager.build_consolidated_index(memory_reserve_mib=0, expected_total_count=total)
                os._exit(0)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        assert code in (0, KILLED), f"step {step}: consolidation failed with exit {code}"

        pid = os.fork()                     # recover and verify in a fresh child
        if not pid:
            try:
                manager = backend().manager
                marker = manager.build_consolidated_index(memory_reserve_mib=0, expected_total_count=total)
                assert marker["count"] == total and manager._verify_published_integrity(marker)
                assert ids() == wanted, "published ids differ"
                assert sources() == kept, "a source shard changed"
                os._exit(0)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
        assert os.waitpid(pid, 0)[1] == 0, f"recovery failed after kill step {step}"
        if code == 0:
            print("OK", step - 1)
            return
    raise AssertionError("consolidation never ran out of kill points")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
