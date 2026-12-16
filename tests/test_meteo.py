import pandas as pd
import pytest

import src.ingest.meteo as meteo
from src.ingest.meteo import RAW_PATH, REGIONS, VARIABLES
from src.ingest.sns import RAW_DIR


def test_regions_match_sns_region_names():
    sns_daily = RAW_DIR / "monitorizacao-sazonal-csh.parquet"
    if not sns_daily.exists():
        pytest.skip("dados do SNS ainda não descarregados")
    sns_regions = set(pd.read_parquet(sns_daily, columns=["ars"])["ars"].unique())
    assert set(REGIONS) <= sns_regions


@pytest.mark.skipif(not RAW_PATH.exists(), reason="dados ainda não descarregados")
def test_meteo_dataset_has_one_row_per_region_and_day():
    df = pd.read_parquet(RAW_PATH)
    assert {"periodo", "ars", *VARIABLES} <= set(df.columns)
    assert not df.duplicated(["periodo", "ars"]).any()
    assert set(df["ars"]) == set(REGIONS)


@pytest.mark.skipif(not RAW_PATH.exists(), reason="dados ainda não descarregados")
def test_meteo_values_are_plausible_for_portugal():
    df = pd.read_parquet(RAW_PATH)
    assert df["temperature_2m_max"].between(-10, 50).all()
    assert (df["precipitation_sum"].dropna() >= 0).all()


def _rows(region, last_day):
    days = pd.date_range("2026-12-01", last_day)
    return pd.DataFrame({"periodo": days, "ars": region, **{v: 10.0 for v in VARIABLES}})


def test_a_region_that_times_out_keeps_its_previous_data(tmp_path, monkeypatch):
    # 2026-12-16: Open-Meteo timed out for the Algarve and the whole day's run stopped.
    monkeypatch.setattr(meteo, "RAW_PATH", tmp_path / "meteo.parquet")
    pd.concat([_rows(r, "2026-12-14") for r in REGIONS]).to_parquet(meteo.RAW_PATH, index=False)

    def download(region, lat, lon, end_date):
        if region == "ARS Algarve":
            raise TimeoutError("Read timed out")
        return _rows(region, "2026-12-15")

    assert meteo.main(download=download) == 0
    saved = pd.read_parquet(meteo.RAW_PATH)
    assert set(saved["ars"]) == set(REGIONS)
    assert saved[saved["ars"] == "ARS Algarve"]["periodo"].max() == pd.Timestamp("2026-12-14")
    assert saved[saved["ars"] == "ARS Norte"]["periodo"].max() == pd.Timestamp("2026-12-15")


def test_without_previous_data_a_failure_still_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(meteo, "RAW_PATH", tmp_path / "meteo.parquet")

    def download(region, lat, lon, end_date):
        raise TimeoutError("Read timed out")

    assert meteo.main(download=download) == 1


def test_a_timeout_is_retried_before_giving_up(monkeypatch):
    calls = []

    def flaky(region, lat, lon, end_date):
        calls.append(region)
        if len(calls) < 3:
            raise TimeoutError("Read timed out")
        return _rows(region, "2026-12-15")

    monkeypatch.setattr(meteo, "download_region", flaky)
    df = meteo.download_with_retries("ARS Algarve", 0.0, 0.0, None, waits=(0, 0))
    assert len(calls) == 3 and not df.empty
