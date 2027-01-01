import tomllib

from ranking.adaptive_weighter import (
    _normalize_bounded_weights,
    save_weights_to_config,
)


def test_adaptive_weights_use_configured_bounds(monkeypatch):
    from ranking import adaptive_weighter

    monkeypatch.setattr(adaptive_weighter.settings, "ADAPTIVE_WEIGHT_MIN", 0.02)
    monkeypatch.setattr(adaptive_weighter.settings, "ADAPTIVE_WEIGHT_MAX", 0.35)
    result = _normalize_bounded_weights({
        "semantic": 0.8,
        "token": 0.1,
        "bm25": 0.1,
    })

    assert abs(sum(result.values()) - 1.0) < 1e-12
    assert all(0.02 <= value <= 0.35 for value in result.values())


def test_adaptive_weight_save_updates_user_toml_not_python_source(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "RANKING_SEMANTIC = 0.4 # keep comment\nRANKING_BM25 = 0.2\n",
        encoding="utf-8",
    )

    result_path = save_weights_to_config(
        {"semantic": 0.31, "bm25": 0.27},
        config_path=str(config_path),
    )
    parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))

    assert result_path == str(config_path)
    assert parsed["RANKING_SEMANTIC"] == 0.31
    assert parsed["RANKING_BM25"] == 0.27
    assert "# keep comment" in config_path.read_text(encoding="utf-8")
    assert (tmp_path / "config.toml.backup").exists()
