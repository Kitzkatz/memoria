import ast
import tomllib
from pathlib import Path


def test_config_template_is_valid_and_covers_every_setting():
    root = Path(__file__).resolve().parents[1]
    config_path = root / "cache" / "config.py"
    template_path = root / "cache" / "config_template.toml"

    template = tomllib.loads(template_path.read_text(encoding="utf-8"))
    tree = ast.parse(config_path.read_text(encoding="utf-8"))
    settings_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Settings"
    )
    fields = {
        node.target.id
        for node in settings_class.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
    }

    assert set(template) == fields


def test_legacy_config_keys_map_to_current_settings(monkeypatch):
    import warnings
    import cache.config as config_module

    monkeypatch.setattr(
        config_module,
        "_load_user_config",
        lambda: {
            "RETRIEVAL_DEADLINE": 0.05,
        },
    )
    monkeypatch.setattr(config_module, "_environment_overrides", lambda: {})

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        settings = config_module._build_settings()

    assert settings.QUERY_RETRIEVAL_DEADLINE_MS == 50.0
    assert settings.RANKING_FEEDBACK == config_module.Settings.model_fields["RANKING_FEEDBACK"].default
    assert len(captured) == 1
