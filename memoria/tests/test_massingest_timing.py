"""Stage timer, rolling windows and the critical-path report."""
import threading

from massingest import timing as T


def test_add_measure_and_snapshot():
    t = T.StageTimer()
    t.add("embed", 1.5)
    t.add("embed", 0.5)
    with t.measure("source"):
        pass
    assert t["embed"] == 2.0 and t["source"] >= 0.0 and t["never_used"] == 0.0
    assert t.snapshot()["embed"] == 2.0


def test_timer_is_thread_safe():
    t = T.StageTimer()

    def work():
        for _ in range(2000):
            t.add("db", 0.001)
            t.count("batches")

    threads = [threading.Thread(target=work) for _ in range(8)]
    [x.start() for x in threads]
    [x.join() for x in threads]
    assert abs(t["db"] - 16.0) < 1e-6 and t.counters["batches"] == 16000


def test_window_report_computes_deltas_and_shares():
    t = T.StageTimer()
    t.reset_window(100.0, {"stored": 0, "embedded": 0}, {})
    t.add("embed", 8.0)
    t.add("journal_write", 1.0)
    t.add("db", 6.0)
    t.add("db_wait", 1.5)
    rep = t.window_report(110.0, {"stored": 1000, "embedded": 1000})
    assert rep["docs"] == 1000 and rep["wall_s"] == 10.0 and rep["docs_per_s"] == 100.0
    assert rep["embed_docs_per_s"] == 125.0
    # db_wait is a main-thread stage (8 + 1 + 1.5 = 10.5s > 10s wall), so nothing is left over
    assert abs(rep["shares"]["embed"] - 0.8) < 1e-9 and rep["shares"]["other"] == 0.0
    assert abs(rep["shares"]["db_wait"] - 0.15) < 1e-9
    assert abs(rep["db_hidden_pct"] - 75.0) < 1e-6


def test_window_is_a_true_delta_after_reset():
    t = T.StageTimer()
    t.add("embed", 5.0)
    t.reset_window(0.0, {"stored": 10, "embedded": 10}, {})
    t.add("embed", 1.0)
    rep = t.window_report(2.0, {"stored": 30, "embedded": 30})
    assert rep["docs"] == 20 and abs(rep["shares"]["embed"] - 0.5) < 1e-9


def test_window_report_none_without_progress():
    t = T.StageTimer()
    t.reset_window(0.0, {"stored": 5}, {})
    assert t.window_report(1.0, {"stored": 5}) is None
    assert t.window_report(0.0, {"stored": 9}) is None


def test_critical_path_sums_to_elapsed_with_unaccounted():
    t = T.StageTimer()
    t.counters["batches"] = 4
    t.add("embed", 6.0)
    t.add("source", 1.0)
    t.add("db", 100.0)            # side stage: must NOT appear on the critical path
    path = t.critical_path(10.0)
    assert [r["stage"] for r in path["rows"]][:2] == ["embed", "source"]
    assert "db" not in [r["stage"] for r in path["rows"]]
    assert abs(path["unaccounted_s"] - 3.0) < 1e-9 and abs(path["unaccounted_pct"] - 30.0) < 1e-9
    assert path["rows"][0]["ms_per_batch"] == 1500.0


def test_critical_path_never_negative_unaccounted():
    t = T.StageTimer()
    t.add("embed", 50.0)
    assert t.critical_path(10.0)["unaccounted_s"] == 0.0


def test_formatters_render_text():
    t = T.StageTimer()
    t.reset_window(0.0, {"stored": 0, "embedded": 0}, {})
    t.add("embed", 4.0)
    t.add("db", 3.0)
    lines = T.format_window(t.window_report(5.0, {"stored": 500, "embedded": 500}))
    assert "100.0 docs/sec" in lines[0] and "embed 80%" in lines[1]
    assert T.format_window(None) == []
    cp = T.format_critical_path(t.critical_path(5.0))
    assert cp[0].startswith("MAIN-THREAD CRITICAL PATH") and any("unaccounted" in l for l in cp)


def test_eta_and_duration_formats():
    assert T.format_eta(0) == "calculating"
    assert T.format_eta(90) == "1m"
    assert T.format_eta(3 * 3600 + 5 * 60) == "3h 5m"
    assert T.format_eta(14 * 86400 + 3600) == "14d 1h 0m"
    assert T.format_duration(65) == "01:05"
    assert T.format_duration(3725) == "1:02:05"
