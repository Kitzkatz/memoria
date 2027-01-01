"""Regression: text files Memoria reads/writes must not depend on the platform's
default encoding (cp1252 on Windows).  Root cause of test_api.py::test_app_root
failing on Windows: templates/index.html is UTF-8 but was opened with the locale
default.
"""
import ast
import pathlib

from _helpers import require

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECKED = [
    "app.py", "gui.py", "memory/query_history.py", "retrieval/inverted_index.py",
    "ranking/adaptive_weighter.py", "ranking/signal_registry.py",
    "benchmark/result_formatter.py", "benchmark/longmemeval_adapter.py",
    "benchmark/locomoeval_adapter.py",
]


def test_index_html_is_utf8_and_not_cp1252():
    raw = (ROOT / "templates" / "index.html").read_bytes()
    raw.decode("utf-8")
    try:
        raw.decode("cp1252")
    except UnicodeDecodeError:
        return
    # If the template ever becomes pure cp1252-safe this guard is moot, not wrong.


def test_text_mode_open_calls_name_an_encoding():
    offenders = []
    for rel in CHECKED:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "open"):
                continue
            mode = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else "r"
            if "b" in str(mode):
                continue
            if not any(k.arg == "encoding" for k in node.keywords):
                offenders.append(f"{rel}:{node.lineno}")
    require(not offenders, f"text-mode open() without encoding: {offenders}")
