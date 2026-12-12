"""事后补算：单独存放、不覆盖、不混进实盘存档。"""

import pandas as pd
import pytest

from qqqnn import live


def _cfg(tmp_path) -> dict:
    return {"paths": {"results": str(tmp_path / "results")}}


def test_backfill_is_separate_and_write_once(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live, "path", lambda cfg, key: tmp_path / key)
    cfg = _cfg(tmp_path)
    day = pd.Timestamp("2026-12-07")
    pred = {"day": "2026-12-07", "target": "2026-12-11", "backfill": True}
    live.save_backfill(cfg, day, pred, {"times": []})
    assert live.backfill_exists(cfg, day)
    assert not live.exists(cfg, day)  # 不算实盘存档
    assert live.list_days(cfg) == []
    with pytest.raises(live.ArchiveExistsError):
        live.save_backfill(cfg, day, pred, {"times": []})
    got = live.backfill_same_target(cfg, "2026-12-11")
    assert [d for d, _ in got] == [day]
    assert live.backfill_same_target(cfg, "2026-12-18") == []
