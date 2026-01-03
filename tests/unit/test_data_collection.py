import pandas as pd
import pytest

from src.data_collection import StockDataCollector
from src.data_collection.providers import StooqAdapter, YahooAdapter


class _DummyResp:
    def __init__(self, status_code=200, text="", headers=None, json_data=None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}
        self._json_data = json_data

    def json(self):
        if self._json_data is None:
            raise ValueError("no json")
        return self._json_data


def test_stooq_url_for_symbol_adds_us_suffix():
    url = StooqAdapter._stooq_url_for_symbol("AAPL")
    assert url == "https://stooq.com/q/d/l/?s=aapl.us&i=d"


def test_stooq_url_for_symbol_keeps_suffix():
    url = StooqAdapter._stooq_url_for_symbol("aapl.us")
    assert url == "https://stooq.com/q/d/l/?s=aapl.us&i=d"


def test_fetch_from_stooq_parses_sorts_and_filters(monkeypatch):
    csv = "\n".join(
        [
            "Date,Open,High,Low,Close,Volume",
            "2020-01-05,10,11,9,10.5,1000",
            "2020-01-03,9,10,8,9.5,900",
            "2020-01-10,12,13,11,12.5,1200",
        ]
    )

    def fake_get(url, headers=None, timeout=None):
        return _DummyResp(status_code=200, text=csv)

    monkeypatch.setattr("src.data_collection.providers.stooq_adapter.requests.get", fake_get)

    collector = StockDataCollector(
        symbol="AAPL",
        start_date="2020-01-04",
        end_date="2020-01-10",
        provider="stooq",
    )
    df = collector.fetch_data()

    assert not df.empty
    assert "Date" in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["Date"])

    # Filter: should include 2020-01-05 and 2020-01-10 (but not 2020-01-03)
    dates = df["Date"].dt.strftime("%Y-%m-%d").tolist()
    assert dates == sorted(dates)
    assert dates == ["2020-01-05", "2020-01-10"]


def test_fetch_from_stooq_raises_on_missing_date(monkeypatch):
    csv = "\n".join(
        [
            "Open,High,Low,Close,Volume",
            "10,11,9,10.5,1000",
        ]
    )

    def fake_get(url, headers=None, timeout=None):
        return _DummyResp(status_code=200, text=csv)

    monkeypatch.setattr("src.data_collection.providers.stooq_adapter.requests.get", fake_get)

    collector = StockDataCollector(
        symbol="AAPL",
        start_date="2020-01-01",
        end_date="2020-01-10",
        provider="stooq",
    )
    with pytest.raises(ValueError, match="Stooq returned no data"):
        collector.fetch_data()


def test_provider_stooq_does_not_call_yfinance(monkeypatch):
    def raise_if_called(*args, **kwargs):
        raise AssertionError("yfinance should not be called when provider='stooq'")

    monkeypatch.setattr("src.data_collection.providers.yahoo_adapter.yf.Ticker", raise_if_called)
    monkeypatch.setattr("src.data_collection.providers.yahoo_adapter.yf.download", raise_if_called)

    csv = "\n".join(
        [
            "Date,Open,High,Low,Close,Volume",
            "2020-01-05,10,11,9,10.5,1000",
        ]
    )

    def fake_get(url, headers=None, timeout=None):
        return _DummyResp(status_code=200, text=csv)

    monkeypatch.setattr("src.data_collection.providers.stooq_adapter.requests.get", fake_get)

    collector = StockDataCollector(
        symbol="AAPL",
        start_date="2020-01-01",
        end_date="2020-01-10",
        provider="stooq",
    )
    df = collector.fetch_data()
    assert len(df) == 1


def test_auto_provider_falls_back_to_stooq_on_429(monkeypatch):
    # Simulate Yahoo being reachable but blocked/rate-limited, causing fallback in provider='auto'
    class _DummyTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def info(self):
            return {"quoteType": "EQUITY", "longName": "Test Corp"}

        def history(self, *args, **kwargs):
            return pd.DataFrame()

    monkeypatch.setattr("src.data_collection.providers.yahoo_adapter.yf.Ticker", lambda s: _DummyTicker(s))
    monkeypatch.setattr("src.data_collection.providers.yahoo_adapter.yf.download", lambda *args, **kwargs: pd.DataFrame())

    monkeypatch.setattr(
        YahooAdapter,
        "_probe_yahoo_quote_endpoint",
        staticmethod(
            lambda symbol, timeout_seconds=10.0: {
                "reachable": True,
                "http_status": 429,
                "symbol_found": None,
                "retry_after_seconds": None,
                "error": "rate limit",
            }
        ),
    )

    expected_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2020-01-05", "2020-01-06"]),
            "Open": [1.0, 2.0],
            "High": [1.0, 2.0],
            "Low": [1.0, 2.0],
            "Close": [1.0, 2.0],
            "Volume": [100, 200],
        }
    )
    
    from src.data_collection.dto import StockDataDTO
    from datetime import datetime
    
    def fake_stooq_fetch(self, symbol, start_date, end_date, **kwargs):
        return StockDataDTO(
            symbol=symbol.upper(),
            data=expected_df,
            start_date=start_date,
            end_date=end_date,
            actual_start_date=expected_df["Date"].min(),
            actual_end_date=expected_df["Date"].max(),
            provider="stooq",
            records_count=len(expected_df),
            fetched_at=datetime.now(),
        )
    
    monkeypatch.setattr(StooqAdapter, "fetch", fake_stooq_fetch)

    collector = StockDataCollector(
        symbol="AAPL",
        start_date="2020-01-01",
        end_date="2020-01-10",
        provider="auto",
    )
    df = collector.fetch_data()
    pd.testing.assert_frame_equal(df, expected_df)


def test_save_data_writes_csv(tmp_path):
    collector = StockDataCollector(symbol="AAPL", provider="stooq")
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2020-01-01"]),
            "Open": [1.0],
            "High": [1.0],
            "Low": [1.0],
            "Close": [1.0],
            "Volume": [10],
        }
    )
    out = tmp_path / "out.csv"
    saved_path = collector.save_data(df, out)

    assert saved_path.exists()
    loaded = pd.read_csv(saved_path)
    assert set(loaded.columns) == set(df.columns)


