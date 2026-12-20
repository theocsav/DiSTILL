from app.validation import validate_config


def _config(stage: str, **extra) -> dict:
    return {"run_name": "niche-demo", "stages": [stage], "check_join_keys": False, **extra}


def test_niche_protocol_stage_is_allowed_and_needs_its_keys(monkeypatch) -> None:
    monkeypatch.setattr("app.validation.QUEUE_POLLER_TOKEN", "")
    errors, _, _ = validate_config(_config("niche_protocol"), check_paths=False)
    assert not any("Invalid stages" in error for error in errors)
    for key in ("protocol_prepared_dir", "protocol_abundances_dir", "protocol_runs"):
        assert any(key in error for error in errors)
    assert not any("cosmx_h5ad_path" in error for error in errors)


def test_visium_cell2loc_stage_is_allowed_and_needs_its_keys(monkeypatch) -> None:
    monkeypatch.setattr("app.validation.QUEUE_POLLER_TOKEN", "")
    errors, _, _ = validate_config(_config("visium_cell2loc"), check_paths=False)
    assert not any("Invalid stages" in error for error in errors)
    assert any("visium_project_root" in error for error in errors)
    assert any("visium_reference_name" in error for error in errors)
