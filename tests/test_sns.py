import struct

import pandas as pd
import pytest

from src.ingest.sns import RAW_DIR, merge_with_history, normalize, parse_wkb_point


def test_parse_wkb_point_reads_lon_lat():
    wkb = bytes([1]) + struct.pack("<Idd", 1, -8.715083, 39.232503)
    assert parse_wkb_point(wkb) == pytest.approx((-8.715083, 39.232503))


def test_parse_wkb_point_ignores_missing_values():
    assert parse_wkb_point(None) is None
    assert parse_wkb_point(b"") is None


def test_normalize_removes_duplicates_and_sorts():
    df = pd.DataFrame({"periodo": ["2024-01-02", "2024-01-01", "2024-01-01"], "valor": [2.0, 1.0, 1.0]})
    result = normalize(df, "periodo")
    assert result["valor"].tolist() == [1.0, 2.0]


DAILY = RAW_DIR / "monitorizacao-sazonal-csh.parquet"

@pytest.mark.skipif(not DAILY.exists(), reason="dados ainda não descarregados")
def test_daily_dataset_has_expected_schema_and_no_duplicate_keys():
    df = pd.read_parquet(DAILY)
    assert {"periodo", "ars", "indicador", "valor"} <= set(df.columns)
    assert not df.duplicated(["periodo", "ars", "indicador"]).any()
    assert df["indicador"].str.startswith("Tempo médio de espera").any()


def test_log_publication_appends_one_row_per_check(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    import src.ingest.sns as sns

    log = tmp_path / "publication_log.csv"
    monkeypatch.setattr(sns, "PUBLICATION_LOG", log)
    sns.log_publication("monitorizacao-sazonal-csh", "2026-10-03", datetime(2026, 10, 7, 8, 0, tzinfo=timezone.utc))
    sns.log_publication("monitorizacao-sazonal-csh", "2026-10-03", datetime(2026, 10, 8, 8, 0, tzinfo=timezone.utc))
    rows = pd.read_csv(log)
    assert list(rows.columns) == ["checked_at", "dataset_id", "last_day"]
    assert rows["checked_at"].tolist() == ["2026-10-07T08:00:00Z", "2026-10-08T08:00:00Z"]
    assert (rows["last_day"] == "2026-10-03").all()


def test_history_the_sns_stops_publishing_is_kept():
    # 2026-12: the flu dataset was cut to start in 2025-09; nine years of history must survive.
    old = pd.DataFrame({"periodo": pd.to_datetime(["2016-11-01", "2025-09-14", "2025-09-15"]), "valor": [1.0, 2.0, 3.0]})
    new = pd.DataFrame({"periodo": pd.to_datetime(["2025-09-15", "2026-12-14"]), "valor": [30.0, 4.0]})
    merged = merge_with_history(new, old, "periodo")
    assert list(merged["periodo"].dt.strftime("%Y-%m-%d")) == ["2016-11-01", "2025-09-14", "2025-09-15", "2026-12-14"]
    assert merged.loc[merged["periodo"] == "2025-09-15", "valor"].item() == 30.0, "the new download wins where both have the day"


def test_a_row_without_a_date_is_dropped():
    df = pd.DataFrame({"periodo": ["2026-12-01", None], "valor": [1.0, None]})
    assert len(normalize(df, "periodo")) == 1
