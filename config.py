# -*- coding: utf-8 -*-
import json
import os
import copy


def ensuredirs(path_or_obj):
    """遞迴建立所有路徑嘅父目錄"""
    if isinstance(path_or_obj, str):
        dirname = os.path.dirname(path_or_obj)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        return
    if isinstance(path_or_obj, dict):
        for v in path_or_obj.values():
            ensuredirs(v)
        return
    if isinstance(path_or_obj, (list, tuple)):
        for v in path_or_obj:
            ensuredirs(v)


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_env_keys(config: dict) -> dict:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    resolved = {}
    for key, value in config.items():
        if isinstance(value, dict):
            resolved[key] = _resolve_env_keys(value)
        elif isinstance(key, str) and key.endswith("_env"):
            real_key = key[:-4]
            env_val = os.environ.get(value, "")
            if not env_val:
                print(f"⚠️  環境變量 {value} 未設定，{real_key} 將為空字串")
            resolved[real_key] = env_val
        else:
            resolved[key] = value
    return resolved


def _validate_config(cfg: dict) -> dict:
    """
    輕量 schema 驗證 + 舊新鍵位對齊
    """
    # -------- top-level defaults --------
    cfg.setdefault("paths", {})
    cfg.setdefault("backtest", {})
    cfg.setdefault("universe", {})
    cfg.setdefault("download", {})
    cfg.setdefault("data", {})
    cfg.setdefault("data_quality", {})
    cfg.setdefault("cost_model", {})

    # -------- nested defaults --------
    cfg["data"].setdefault("price", {})
    cfg["data"].setdefault("validation", {})
    cfg["data"].setdefault("download", {})
    cfg["data"].setdefault("universe", {})

    # 兼容：如果 config.yaml 寫喺 data.download，就同步到 top-level download
    if cfg["data"].get("download"):
        cfg["download"] = _deep_merge(cfg["download"], cfg["data"]["download"])

    # 兼容：如果 config.yaml 寫喺 data.universe，就同步到 top-level universe
    if cfg["data"].get("universe"):
        cfg["universe"] = _deep_merge(cfg["universe"], cfg["data"]["universe"])

    # 兼容：validation 落 data.validation，轉一份去 data_quality
    if cfg["data"].get("validation"):
        v = cfg["data"]["validation"]
        if "max_missing_pct" in v:
            cfg["data_quality"]["max_missing_pct"] = v["max_missing_pct"]
        if "max_quality_issue_pct" in v:
            cfg["data_quality"]["max_quality_issue_pct"] = v["max_quality_issue_pct"]
        if "min_data_points" in v:
            cfg["data_quality"]["min_data_points"] = v["min_data_points"]

    # -------- backtest --------
    bt = cfg["backtest"]
    bt["initial_capital"] = float(bt.get("initial_capital", 100000.0))
    if bt["initial_capital"] <= 0:
        bt["initial_capital"] = 100000.0

    bt["calendar_ticker"] = str(bt.get("calendar_ticker", "SPY")).upper()
    bt["allow_fractional"] = bool(bt.get("allow_fractional", True))
    bt["commission_rate"] = float(bt.get("commission_rate", 0.001))
    bt["slippage"] = float(bt.get("slippage", 0.001))
    bt["min_commission"] = float(bt.get("min_commission", 1.0))
    bt["benchmark"] = str(bt.get("benchmark", "SPY")).upper()
    bt["execution_policy"] = str(bt.get("execution_policy", "next_open"))
    bt["execution_delay"] = int(bt.get("execution_delay", 1))
    bt["order_expiry_bars"] = int(bt.get("order_expiry_bars", 5))

    # -------- download --------
    dl = cfg["download"]
    dl["max_workers"] = int(dl.get("max_workers", 10))
    if dl["max_workers"] < 1:
        dl["max_workers"] = 1

    # 同步回 data.download
    cfg["data"]["download"] = _deep_merge(cfg["data"]["download"], dl)

    # -------- data.price --------
    dp = cfg["data"]["price"]
    dp.setdefault("start_date", "2015-01-01")
    dp.setdefault("end_date", None)

    # -------- data paths --------
    default_paths = {
        "raw_data": "data/raw",
        "processed_data": "data/processed",
        "prices_dir": "data/prices",
        "universe_file": "data/universe.csv",
        "clean_universe_file": "data/clean_universe.csv",
        "log_file": "logs/system.log",
        "failed_file": "data/failed_tickers.csv",
    }
    for k, v in default_paths.items():
        cfg["paths"].setdefault(k, v)

    # -------- layer-friendly flat keys（重點）--------
    # DataLayer / DataHub 直接讀的 key
    cfg.setdefault("cache_dir", cfg["data"].get("cache_dir", "data/price_cache"))
    cfg.setdefault("hub_cache_dir", cfg["data"].get("hub_cache_dir", "data/hub_cache"))

    # DataValidator 直接讀的 key
    cfg.setdefault("min_data_points", int(cfg["data_quality"].get("min_data_points", 252)))
    cfg.setdefault("max_missing_pct", float(cfg["data_quality"].get("max_missing_pct", 0.10)))
    cfg.setdefault("max_quality_issue_pct", float(cfg["data_quality"].get("max_quality_issue_pct", 0.05)))

    # universe cache dir（俾 HistoricalSP500）
    cfg.setdefault(
        "universe_cache_dir",
        cfg["data"].get("universe", {}).get("cache_dir", "data/universe_cache")
    )

    return cfg


def load_config(config_path: str = "config.yaml"):
    """
    統一優先讀 config.yaml，找不到再 fallback config.json
    """
    default_config = {
        "data": {
            "cache_dir": "data/price_cache",
            "hub_cache_dir": "data/hub_cache",
            "price": {
                "start_date": "2015-01-01",
                "end_date": None,
            },
            "validation": {
                "min_data_points": 252,
                "max_missing_pct": 0.10,
                "max_quality_issue_pct": 0.05,
            },
            "download": {
                "max_workers": 10,
            },
            "universe": {
                "use_historical": True,
                "cache_dir": "data/universe_cache",
            },
        },
        "backtest": {
            "initial_capital": 100000.0,
            "calendar_ticker": "SPY",
            "allow_fractional": True,
            "commission_rate": 0.001,
            "slippage": 0.001,
            "min_commission": 1.0,
            "benchmark": "SPY",
            "execution_policy": "next_open",
            "execution_delay": 1,
            "order_expiry_bars": 5,
        },
        "universe": {
            "extra_etfs": ["QQQ", "AAPL", "NVDA", "TSLA", "MSFT"],
            "use_historical": False,
            "cache_days": 7,
        },
        "data_quality": {
            "use_clean_universe": False,
            "max_missing_pct": 0.2,
            "max_spike_count": 5,
            "max_quality_issue_pct": 0.05,
            "min_data_points": 252,
        },
        "paths": {
            "raw_data": "data/raw",
            "processed_data": "data/processed",
            "prices_dir": "data/prices",
            "universe_file": "data/universe.csv",
            "clean_universe_file": "data/clean_universe.csv",
            "log_file": "logs/system.log",
            "failed_file": "data/failed_tickers.csv",
        },
        "download": {"max_workers": 10},
        "cost_model": {},
    }

    candidates = [config_path]
    if config_path == "config.yaml":
        candidates.append("config.json")

    loaded = False
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            if path.endswith(".yaml") or path.endswith(".yml"):
                try:
                    import yaml
                except ImportError:
                    print("⚠️ 未安裝 PyYAML，無法讀取 yaml，將嘗試 json。")
                    continue
                with open(path, "r", encoding="utf-8") as f:
                    file_config = yaml.safe_load(f) or {}
            else:
                with open(path, "r", encoding="utf-8") as f:
                    file_config = json.load(f)

            default_config = _deep_merge(default_config, file_config)
            loaded = True
            break
        except Exception as e:
            print(f"Warning: 無法讀取 {path}: {e}")

    if not loaded:
        print("ℹ️ 未找到 config 檔，使用預設配置。")

    default_config = _resolve_env_keys(default_config)
    default_config = _validate_config(default_config)

    # 自動建立 paths 目錄
    ensuredirs(default_config.get("paths", {}))
    # cache 目錄都建好
    ensuredirs(default_config.get("cache_dir", "data/price_cache/dummy.txt"))
    ensuredirs(default_config.get("hub_cache_dir", "data/hub_cache/dummy.txt"))

    return default_config


def loadconfig(_config_path=None):
    return load_config(_config_path or "config.yaml")