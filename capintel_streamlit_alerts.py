
import os
import json
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, timezone

st.set_page_config(page_title="CapIntel — Auto Signals + Alerts", page_icon="🚨")

st.title("🚨 CapIntel — Авто‑сигналы + Пуш‑алерты")
st.caption("ИИ сам выбирает масштаб (Daily/Weekly), даёт три горизонта и может отправлять веб‑хуки при касании уровней. Методика не раскрывается.")

def map_polygon_ticker(asset_type: str, ticker: str) -> str:
    t = ticker.upper().strip()
    if asset_type == "crypto":
        if not t.startswith("X:"): t = "X:" + t
    elif asset_type == "forex":
        if not t.startswith("C:"): t = "C:" + t
    return t

def polygon_aggs(ticker: str, mult: int, timespan: str, date_from: str, date_to: str, api_key: str):
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/{mult}/{timespan}/{date_from}/{date_to}"
    params = {"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": api_key}
    r = requests.get(url, params=params, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"Polygon error {r.status_code}: {r.text[:200]}")
    return r.json()

def polygon_last_close(ticker: str, api_key: str):
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/prev"
    params = {"adjusted":"true","apiKey": api_key}
    r = requests.get(url, params=params, timeout=15)
    if r.status_code == 200 and r.json().get("results"):
        return float(r.json()["results"][0]["c"])
    today = datetime.utcnow().date()
    url2 = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/minute/{today}/{today}"
    params2 = {"adjusted":"true","sort":"desc","limit":1,"apiKey": api_key}
    r2 = requests.get(url2, params=params2, timeout=15)
    if r2.status_code == 200 and r2.json().get("results"):
        return float(r2.json()["results"][0]["c"])
    raise RuntimeError(f"Cannot fetch last close for {ticker}: {r.text[:120]} | {r2.text[:120]}")

def to_df_aggs(json_data):
    results = json_data.get("results", [])
    if not results:
        return pd.DataFrame(columns=["ts","open","high","low","close","volume"])
    df = pd.DataFrame(results)
    df.rename(columns={"t":"ts","o":"open","h":"high","l":"low","c":"close","v":"volume"}, inplace=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert("UTC")
    df = df[["dt","open","high","low","close","volume"]].set_index("dt").sort_index()
    return df

def resample_to_weekly(df_daily: pd.DataFrame) -> pd.DataFrame:
    o = df_daily["open"].resample("1W-FRI").first()
    h = df_daily["high"].resample("1W-FRI").max()
    l = df_daily["low"].resample("1W-FRI").min()
    c = df_daily["close"].resample("1W-FRI").last()
    v = df_daily["volume"].resample("1W-FRI").sum()
    out = pd.concat([o,h,l,c,v], axis=1)
    out.columns = ["open","high","low","close","volume"]
    out.dropna(inplace=True)
    return out

def heiken_ashi(df: pd.DataFrame) -> pd.DataFrame:
    ha = df.copy()
    ha["ha_close"] = (ha["open"] + ha["high"] + ha["low"] + ha["close"]) / 4.0
    ha["ha_open"] = np.nan
    if not ha.empty:
        ha.iloc[0, ha.columns.get_loc("ha_open")] = (ha["open"].iloc[0] + ha["close"].iloc[0]) / 2.0
        for i in range(1, len(ha)):
            prev = ha.iloc[i-1]
            ha.iloc[i, ha.columns.get_loc("ha_open")] = (prev["ha_open"] + prev["ha_close"]) / 2.0
    ha["ha_high"] = ha[["high","ha_open","ha_close"]].max(axis=1)
    ha["ha_low"] = ha[["low","ha_open","ha_close"]].min(axis=1)
    ha["ha_dir"] = np.where(ha["ha_close"] >= ha["ha_open"], 1, -1)
    return ha

def fib_reference_levels(prev_high: float, prev_low: float, prev_close: float):
    rng = prev_high - prev_low
    mid = (prev_high + prev_low + prev_close) / 3.0
    upper = [mid + 0.382*rng, mid + 0.618*rng, mid + 1.0*rng]
    lower = [mid - 0.382*rng, mid - 0.618*rng, mid - 1.0*rng]
    return {"mid": mid, "upper": upper, "lower": lower}

def count_last_run(series: pd.Series) -> int:
    if len(series) == 0: return 0
    last = series.iloc[-1]; run = 0
    for v in series[::-1]:
        if v == last: run += 1
        else: break
    return run * (1 if last == 1 else -1)

def nearest_level(price: float, levels: list):
    arr = np.array(levels, dtype=float)
    idx = np.abs(arr - price).argmin()
    return float(arr[idx])

def clip_conf(x): return float(max(0.45, min(0.9, x)))

def analyze_scale(df_tf: pd.DataFrame, long_run_thr: int):
    ha = heiken_ashi(df_tf)
    if len(ha) < 10:
        return None
    prev = ha.iloc[:-1].tail(1)
    prev_high, prev_low, prev_close = float(prev["high"]), float(prev["low"]), float(prev["close"])
    refs = fib_reference_levels(prev_high, prev_low, prev_close)
    price = float(ha["close"].iloc[-1])
    dir_run = count_last_run(ha["ha_dir"])
    run_len = abs(dir_run)
    up_near = abs(price - nearest_level(price, refs["upper"])) / price <= 0.012
    low_near = abs(price - nearest_level(price, refs["lower"])) / price <= 0.012
    score = 0.0
    if up_near and dir_run > 0 and run_len >= long_run_thr: score += 2.0
    if low_near and dir_run < 0 and run_len >= long_run_thr: score -= 2.0
    if up_near: score += 0.5
    if low_near: score -= 0.5
    return {"ha":ha,"refs":refs,"price":price,"dir_run":dir_run,"run_len":run_len,
            "near_upper":up_near,"near_lower":low_near,"score":score}

def r2(x): return float(np.round(x, 2))
def zone(a,b): return [r2(min(a,b)), r2(max(a,b))]

def build_signal_from_context(ticker: str, daily_ctx, weekly_ctx):
    ctx = weekly_ctx if abs(weekly_ctx["score"]) >= abs(daily_ctx["score"]) else daily_ctx
    price = ctx["price"]; refs = ctx["refs"]; dir_run = ctx["dir_run"]; run_len = abs(dir_run)
    near_upper, near_lower = ctx["near_upper"], ctx["near_lower"]
    mid = refs["mid"]; upper, lower = refs["upper"], refs["lower"]

    if near_upper and dir_run > 0 and run_len >= (4 if ctx is weekly_ctx else 8):
        entry = zone(price*0.992, price*1.004)
        t1 = r2((price + mid)/2.0)
        t2 = r2(max(mid, lower[0]))
        out = {
            "short_term": {"timeframe":"1-5 days","stance":"SHORT",
                "entry_zone":entry,"targets":[t1,t2],"stop":r2(price*1.02),
                "confidence":clip_conf(0.74),
                "comment":"Цена у верхней границы после длинного хода без передышки. Жду волну вниз к сильной поддержке, по пути возможны короткие остановки."},
            "mid_term": {"timeframe":"1-4 weeks","stance":"SHORT",
                "entry_zone":entry,"targets":[t2],"stop":r2(price*1.03),
                "confidence":clip_conf(0.66),
                "comment":"Если продавцы удержат контроль, движение продолжится в сторону ключевой зоны ниже. Резкий вынос вверх и закрепление — пересмотр плана."},
            "long_term": {"timeframe":"1-6 months","stance":"SHORT",
                "entry_zone":entry,"targets":[t2],"stop":r2(price*1.035),
                "confidence":clip_conf(0.78),
                "comment":"Базовый сценарий — постепенный откат к сильной поддержке. В этой области смотрю реакцию и решаю, разворачивать ли идею в рост."}
        }
    elif near_lower and dir_run < 0 and run_len >= (4 if ctx is weekly_ctx else 8):
        entry = zone(price*0.996, price*1.008)
        t1 = r2((price + mid)/2.0)
        t2 = r2(min(mid, upper[0]))
        out = {
            "short_term": {"timeframe":"1-5 days","stance":"BUY",
                "entry_zone":entry,"targets":[t1,t2],"stop":r2(price*0.98),
                "confidence":clip_conf(0.72),
                "comment":"Цена у нижней границы после затяжного снижения. Жду отскок к ближней сильной зоне выше."},
            "mid_term": {"timeframe":"1-4 weeks","stance":"BUY",
                "entry_zone":entry,"targets":[t2],"stop":r2(price*0.97),
                "confidence":clip_conf(0.64),
                "comment":"Если покупатели удержат инициативу, потенциал движения сохранится. Слабая реакция — выхожу и жду новую точку."},
            "long_term": {"timeframe":"1-6 months","stance":"BUY",
                "entry_zone":entry,"targets":[t2],"stop":r2(price*0.965),
                "confidence":clip_conf(0.76),
                "comment":"Основной сценарий — движение к ключевому сопротивлению. Там оценю шансы продолжения и частично зафиксирую."}
        }
    else:
        stance = "SHORT" if dir_run > 0 else "BUY"
        entry = zone(price*0.995, price*1.005)
        t1 = r2(price * (0.99 if dir_run > 0 else 1.01))
        t2 = r2(price * (0.98 if dir_run > 0 else 1.02))
        stop = r2(price * (1.015 if dir_run > 0 else 0.985))
        out = {
            "short_term": {"timeframe":"1-5 days","stance":stance,
                "entry_zone":entry,"targets":[t1,t2],"stop":stop,
                "confidence":clip_conf(0.62),
                "comment":"Рынок в балансе, явного преимущества нет. Беру краткую идею от текущих цен с жёстким контролем риска."},
            "mid_term": {"timeframe":"1-4 weeks","stance":"WAIT",
                "entry_zone":None,"targets":None,"stop":None,
                "confidence":clip_conf(0.56),
                "comment":"Жду подхода к сильной зоне и подтверждения реакции. Там появится преимущество."},
            "long_term": {"timeframe":"1-6 months","stance":"WAIT",
                "entry_zone":None,"targets":None,"stop":None,
                "confidence":clip_conf(0.60),
                "comment":"Долгосрочно интереснее работать от ключевых областей. Жду подхода цены к ним."}
        }

    pack = {
        "id": int(datetime.utcnow().timestamp()) % 10_000_000,
        "ticker": ticker,
        "signal_datetime": datetime.utcnow().replace(tzinfo=timezone.utc).isoformat().replace("+00:00","Z"),
        "dominant_scale": "Weekly" if abs(weekly_ctx["score"]) >= abs(daily_ctx["score"]) else "Daily",
        **out,
        "next_check": (datetime.utcnow() + timedelta(days=7)).date().isoformat(),
        "cancel_conditions": [
            "Резкий импульс против идеи и закрепление выше/ниже ключевой зоны",
            "Новостной фактор с расширением спрэда"
        ]
    }
    return pack

def plot_price(series, title):
    fig, ax = plt.subplots()
    ax.plot(series.index, series.values)
    ax.set_title(title); ax.set_xlabel("Date"); ax.set_ylabel("Close")
    st.pyplot(fig)

st.sidebar.header("Данные")
api_key = st.sidebar.text_input("Polygon API Key", value=os.environ.get("POLYGON_API_KEY",""), type="password")
asset_type = st.sidebar.selectbox("Тип актива", ["stocks/etf", "crypto", "forex"])
ticker_input = st.sidebar.text_input("Тикер", value="QQQ")
history_days = st.sidebar.slider("История (дней)", 360, 1200, 720, 30)

st.sidebar.header("Алерты (веб‑хуки)")
webhook_url = st.sidebar.text_input("Webhook URL", value="", help="URL твоего сервера/бота. Отправляется POST JSON при событии.")
poll_secs = st.sidebar.slider("Интервал опроса (сек)", 30, 300, 60, 10)
monitor_minutes = st.sidebar.slider("Длительность мониторинга (мин)", 5, 180, 30, 5)
alert_on_entry = st.sidebar.checkbox("Сигнал при входе в зону", True)
alert_on_targets = st.sidebar.checkbox("Сигнал при достижении целей", True)
alert_on_stop = st.sidebar.checkbox("Сигнал при касании стопа", True)

run_btn = st.sidebar.button("Проанализировать")
monitor_btn = st.sidebar.button("▶ Запустить мониторинг (с алертами)")

if "fired" not in st.session_state:
    st.session_state["fired"] = set()

def build_and_show():
    t_pol = map_polygon_ticker(asset_type, ticker_input)
    date_to = datetime.utcnow().date()
    date_from = (datetime.utcnow() - timedelta(days=int(history_days))).date()
    data_json = polygon_aggs(t_pol, 1, "day", str(date_from), str(date_to), api_key)
    df_daily = to_df_aggs(data_json)
    if df_daily.empty:
        st.error("Пустые данные."); return None, None, None
    df_weekly = resample_to_weekly(df_daily)
    daily_ctx = analyze_scale(df_daily, long_run_thr=8)
    weekly_ctx = analyze_scale(df_weekly, long_run_thr=4)
    if daily_ctx is None or weekly_ctx is None:
        st.error("Недостаточно истории."); return None, None, None
    pack = build_signal_from_context(ticker_input.upper(), daily_ctx, weekly_ctx)

    st.success(f"Готово · Доминирующий масштаб: {pack['dominant_scale']}")
    st.write(f"Последняя цена: {df_daily['close'].iloc[-1]:.2f}")
    plot_price(df_daily['close'].tail(180), f"{ticker_input.upper()} — Daily (close)")
    plot_price(df_weekly['close'].tail(104), f"{ticker_input.upper()} — Weekly (close)")

    st.markdown("---")
    st.subheader("📄 Human-readable")
    st.caption(f"Сигнал от: {pack['signal_datetime']} · Следующая проверка: {pack['next_check']} · Отмена: {', '.join(pack['cancel_conditions'])}")
    for key, title in [("short_term","Краткосрок (1–5 дней)"),
                       ("mid_term","Среднесрок (1–4 недели)"),
                       ("long_term","Долгосрок (1–6 месяцев)")]:
        h = pack[key]; conf = int(h['confidence']*100)
        with st.expander(f"{title} · {h['stance']} · Уверенность: {conf}%"):
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Вход:**", h["entry_zone"] if h["entry_zone"] is not None else "—")
                st.write("**Цели:**", h["targets"] if h["targets"] is not None else "—")
                st.write("**Стоп:**", h["stop"] if h["stop"] is not None else "—")
            with c2:
                st.write("**Комментарий:**", h["comment"])

    st.markdown("---")
    st.subheader("🗂 JSON")
    st.code(json.dumps(pack, ensure_ascii=False, indent=2), language="json")
    st.download_button("📥 Скачать сигнал", data=json.dumps(pack, ensure_ascii=False, indent=2),
                       file_name=f"{ticker_input.upper()}_signal.json", mime="application/json")
    return pack, t_pol, df_daily

def send_webhook(url: str, event_type: str, payload: dict):
    if not url: return
    try:
        requests.post(url, json={"event": event_type, **payload}, timeout=10)
    except Exception as e:
        st.warning(f"Ошибка отправки веб‑хука: {e}")

def price_hits_level(px: float, level: float, tol_frac=0.0005):
    return abs(px - level) / max(1e-9, level) <= tol_frac

pack = None; t_pol=None; df_daily=None
if run_btn:
    if not api_key: st.error("Укажи Polygon API Key."); st.stop()
    pack, t_pol, df_daily = build_and_show()

if monitor_btn:
    if not api_key: st.error("Укажи Polygon API Key."); st.stop()
    if not webhook_url:
        st.warning("Webhook URL пуст — мониторинг без отправки уведомлений.")
    pack, t_pol, df_daily = build_and_show()
    if pack is None: st.stop()

    end_time = time.time() + monitor_minutes * 60
    entry_levels, target_levels, stop_levels = [], [], []
    for hz in ["short_term","mid_term","long_term"]:
        h = pack[hz]
        if h["entry_zone"] is not None:
            entry_levels += h["entry_zone"] if isinstance(h["entry_zone"], list) else [h["entry_zone"]]
        if h["targets"] is not None:
            target_levels += h["targets"]
        if h["stop"] is not None and not isinstance(h["stop"], list):
            stop_levels.append(h["stop"])

    st.info("Мониторинг запущен. Окно нужно держать открытым.")
    while time.time() < end_time:
        try:
            last_px = polygon_last_close(t_pol, api_key)
        except Exception as e:
            st.warning(f"Не удалось получить цену: {e}")
            time.sleep(poll_secs); continue

        st.write(f"{datetime.utcnow().strftime('%H:%M:%S')} · Цена {ticker_input.upper()}: {last_px:.4f}")
        if alert_on_entry:
            for lvl in entry_levels:
                key = f"entry:{lvl}"
                if key not in st.session_state["fired"] and price_hits_level(last_px, lvl):
                    st.session_state["fired"].add(key)
                    send_webhook(webhook_url, "entry_touch", {"ticker": ticker_input.upper(), "level": lvl, "price": last_px})
                    st.success(f"ENTRY touch @ {lvl}")

        if alert_on_targets:
            for lvl in target_levels:
                key = f"target:{lvl}"
                if key not in st.session_state["fired"] and price_hits_level(last_px, lvl):
                    st.session_state["fired"].add(key)
                    send_webhook(webhook_url, "target_hit", {"ticker": ticker_input.upper(), "level": lvl, "price": last_px})
                    st.success(f"TARGET hit @ {lvl}")

        if alert_on_stop:
            for lvl in stop_levels:
                key = f"stop:{lvl}"
                if key not in st.session_state["fired"] and price_hits_level(last_px, lvl):
                    st.session_state["fired"].add(key)
                    send_webhook(webhook_url, "stop_hit", {"ticker": ticker_input.upper(), "level": lvl, "price": last_px})
                    st.error(f"STOP hit @ {lvl}")

        time.sleep(poll_secs)

    st.success("Мониторинг завершён.")
else:
    st.info("Чтобы включить пуш‑алерты, укажи Webhook URL и нажми «▶ Запустить мониторинг». Это не фоновый сервис — вкладку держи открытой.")
