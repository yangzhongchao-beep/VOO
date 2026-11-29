import os
import json
import datetime
import pandas as pd
import yfinance as yf
from google import genai

LOG_FILE = "history_log.json"
STATE_FILE = "strategy_state.json"
REPORT_FILE = "README.md"

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def call_gemini_json(prompt):
    candidate_models = []
    try:
        for m in client.models.list():
            name = getattr(m, "name", "").replace("models/", "")
            actions = getattr(m, "supported_actions", []) or []
            if "flash" in name and "lite" not in name and "image" not in name and "audio" not in name:
                if not actions or "generateContent" in actions:
                    candidate_models.append(name)
    except Exception:
        pass

    fallback_order = [
        "gemini-3-flash-preview",
        "gemini-flash-latest",
        "gemini-3.0-flash",
        "gemini-2.5-flash-preview-09-2025",
    ]
    ordered_models = []
    for m in fallback_order + candidate_models:
        if m and m not in ordered_models:
            ordered_models.append(m)

    last_err = None
    for model_name in ordered_models:
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            raw = resp.text.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw.rsplit("```", 1)[0]
            return json.loads(raw.strip())
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"所有候选模型均调用失败: {last_err}")


def fetch_voo_valuation(us10y_yield):
    """获取 VOO 滚动市盈率(PE-TTM)、股息率及股权风险溢价(ERP)"""
    val_info = {"pe_ttm": None, "dividend_yield_pct": None, "erp_pct": None, "valuation_note": "常规估值区间"}
    try:
        info = yf.Ticker("VOO").info
        pe = info.get("trailingPE")
        div_yield = info.get("dividendYield") or info.get("yield")
        if pe and pe > 0:
            pe = round(float(pe), 2)
            earnings_yield = 100.0 / pe
            erp = round(earnings_yield - us10y_yield, 2)
            val_info["pe_ttm"] = pe
            val_info["erp_pct"] = erp
            if pe >= 28:
                val_info["valuation_note"] = f"PE {pe}倍处于历史偏高区，股权风险溢价 {erp:+.2f}%"
            elif pe <= 20:
                val_info["valuation_note"] = f"PE {pe}倍处于历史低估区，股权风险溢价 {erp:+.2f}%"
            else:
                val_info["valuation_note"] = f"PE {pe}倍处于合理偏中高区，股权风险溢价 {erp:+.2f}%"
        if div_yield:
            dy = round(float(div_yield) * 100, 2) if div_yield < 0.2 else round(float(div_yield), 2)
            val_info["dividend_yield_pct"] = dy
    except Exception:
        pass
    return val_info


def fetch_market_data():
    tickers = ["^GSPC", "VOO", "^VIX", "^TNX", "^IRX", "DX-Y.NYB"]
    raw = yf.download(tickers, period="10y", interval="1d", progress=False)
    close_df, high_df, low_df, vol_df = raw["Close"], raw["High"], raw["Low"], raw["Volume"]

    df = pd.DataFrame(index=close_df.index)
    df["Close"] = close_df["^GSPC"]
    df["High"] = high_df["^GSPC"]
    df["Low"] = low_df["^GSPC"]
    df["Volume"] = vol_df["^GSPC"]
    df = df.dropna(subset=["Close"])

    df["Ret_1D"] = df["Close"].pct_change()
    df["Next_1D"] = df["Close"].pct_change(1).shift(-1)
    df["Next_1W"] = df["Close"].pct_change(5).shift(-5)
    df["Next_1M"] = df["Close"].pct_change(21).shift(-21)
    df["Next_1Q"] = df["Close"].pct_change(63).shift(-63)

    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA60"] = df["Close"].rolling(60).mean()
    df["MA120"] = df["Close"].rolling(120).mean()
    df["MA200"] = df["Close"].rolling(200).mean()
    std20 = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["MA20"] + 2 * std20
    df["BB_Lower"] = df["MA20"] - 2 * std20

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI14"] = 100 - (100 / (1 + gain / loss))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD_Hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()

    latest = df.iloc[-1]
    rsi_now = latest["RSI14"]
    above_ma20 = latest["Close"] > latest["MA20"]

    hist = df.dropna(subset=["RSI14", "MA20"])
    similar = hist[
        (hist["RSI14"].between(rsi_now - 6, rsi_now + 6))
        & ((hist["Close"] > hist["MA20"]) == above_ma20)
    ]

    def calc_prob(col, default_val):
        s = similar[col].dropna()
        return round(float((s > 0).mean() * 100), 1) if len(s) > 15 else default_val

    voo_s = close_df["VOO"].dropna()
    vix_s = close_df["^VIX"].dropna()
    tnx_s = close_df["^TNX"].dropna()
    irx_s = close_df["^IRX"].dropna()
    dxy_s = close_df["DX-Y.NYB"].dropna()
    us10y = round(float(tnx_s.iloc[-1]), 3)

    return {
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "sp500_close": round(float(latest["Close"]), 2),
        "sp500_change_pct": round(float(latest["Ret_1D"] * 100), 2),
        "vol_ratio_20d": round(float(latest["Vol_Ratio"]), 2),
        "voo_close": round(float(voo_s.iloc[-1]), 2),
        "voo_change_pct": round(float(voo_s.pct_change().iloc[-1] * 100), 2),
        "valuation": fetch_voo_valuation(us10y),
        "levels": {
            "ma20": round(float(latest["MA20"]), 2),
            "ma60": round(float(latest["MA60"]), 2),
            "ma120": round(float(latest["MA120"]), 2),
            "ma200": round(float(latest["MA200"]), 2),
            "bb_upper": round(float(latest["BB_Upper"]), 2),
            "bb_lower": round(float(latest["BB_Lower"]), 2),
            "recent_60d_high": round(float(df["High"].tail(60).max()), 2),
            "recent_60d_low": round(float(df["Low"].tail(60).min()), 2),
        },
        "rsi14": round(float(latest["RSI14"]), 2),
        "macd_hist": round(float(latest["MACD_Hist"]), 3),
        "vix_close": round(float(vix_s.iloc[-1]), 2),
        "vix_change_pct": round(float(vix_s.pct_change().iloc[-1] * 100), 2),
        "us10y_yield": us10y,
        "us10y_change_bp": round(float(tnx_s.diff().iloc[-1] * 100), 1),
        "fed_proxy_3m_yield": round(float(irx_s.iloc[-1]), 3),
        "dxy_close": round(float(dxy_s.iloc[-1]), 2),
        "dxy_change_pct": round(float(dxy_s.pct_change().iloc[-1] * 100), 2),
        "hist_probs": {
            "sample_count": int(len(similar)),
            "prob_1d": calc_prob("Next_1D", 54.0),
            "prob_1w": calc_prob("Next_1W", 58.0),
            "prob_1m": calc_prob("Next_1M", 64.0),
            "prob_1q": calc_prob("Next_1Q", 72.0),
        },
    }


def review_yesterday(snapshot, logs, state):
    if not logs:
        return "首次运行，已建立包含PE估值与股债利差的VOO分析基准。", state

    last_pred = logs[-1]
    if last_pred.get("reviewed_for_date") == snapshot["date"]:
        return last_pred.get("review_summary", "今日已完成复盘。"), state
    if last_pred["predict_based_on_date"] == snapshot["date"]:
        return "美股尚未开启新交易日（周末或休市期间），沿用最新分析。", state

    actual_up = snapshot["sp500_change_pct"] > 0
    pred_up = last_pred["forecast"]["1d"]["up_prob"] >= 50
    is_correct = actual_up == pred_up

    prompt = f"""
你是量化策略复盘专家。对比昨日日线预测与最新实际收盘结果，更新策略权重与教训库。
【昨日预测】：{json.dumps(last_pred["forecast"]["1d"], ensure_ascii=False)}
【最新实际结果({snapshot['date']})】：涨跌幅 {snapshot['sp500_change_pct']}%，VIX变化 {snapshot['vix_change_pct']}%，10Y美债变化 {snapshot['us10y_change_bp']}bp，当前估值：{snapshot['valuation']['valuation_note']}
【当前策略状态】：{json.dumps(state, ensure_ascii=False)}

严格返回纯 JSON（不要包含 Markdown 标记），包含字段：
- "review_summary": "一句话总结昨日预测对错及核心原因（45字以内）"
- "updated_weights": 权重字典（总和为1.0，键为 trend_ma, momentum_rsi_macd, valuation_erp, vix_sentiment, macro_rates_dxy, hist_base_rate）
- "new_lessons": 精简经验列表（最多保留最近5条核心规律）
"""
    res = call_gemini_json(prompt)

    last_pred["reviewed_for_date"] = snapshot["date"]
    last_pred["actual_change_pct"] = snapshot["sp500_change_pct"]
    last_pred["is_correct"] = is_correct
    last_pred["review_summary"] = res["review_summary"]

    state["weights"] = res.get("updated_weights", state["weights"])
    state["lessons"] = res.get("new_lessons", state["lessons"])
    state["total_predictions"] = state.get("total_predictions", 0) + 1
    if is_correct:
        state["correct_predictions"] = state.get("correct_predictions", 0) + 1

    return res["review_summary"], state


def predict_multi_horizon(snapshot, state):
    prompt = f"""
你是服务于【每月定投 VOO】投资者的量化策略分析师。请结合技术面、PE-TTM与股权风险溢价(ERP)估值、美债利率、10年历史统计及进化后的权重，给出短中长期结合的分析。
注意：PE估值主要影响1M（月度）和1Q（季度）定投节奏与中长期回报预期，1D和1W主要看量价与情绪。
【最新市场与估值数据】：{json.dumps(snapshot, ensure_ascii=False)}
【进化后的权重与历史教训】：{json.dumps(state, ensure_ascii=False)}

严格返回纯 JSON（不要包含 Markdown 标记），包含以下结构：
{{
  "forecast": {{
    "1d": {{"up_prob": 整数, "reason": "下一交易日核心逻辑（35字以内）"}},
    "1w": {{"up_prob": 整数, "reason": "下一周波段趋势逻辑（35字以内）"}},
    "1m": {{"up_prob": 整数, "reason": "下个月定投周期逻辑（结合均线与估值，35字以内）"}},
    "1q": {{"up_prob": 整数, "reason": "下个季度宏观利率与PE估值消化逻辑（35字以内）"}}
  }},
  "support_resistance": {{
    "stance": "用一句话通俗概括当前处于什么位置",
    "resistance_desc": "简述上方压力/阻力位大致区间及含义（45字以内）",
    "support_desc": "简述下方支撑位大致区间及含义（45字以内）"
  }},
  "dca_action": "结合当前PE估值水位与技术位置，给出本月定投VOO的简短建议（45字以内）"
}}
"""
    return call_gemini_json(prompt)


def render_webpage_markdown(snapshot, pred_data, review_summary, state):
    hk_now = (datetime.datetime.utcnow() + datetime.timedelta(hours=8)).strftime("%Y-%m-%d %H:%M HKT")
    acc_str = (
        f"{state['correct_predictions']}/{state['total_predictions']} "
        f"({round(state['correct_predictions']/state['total_predictions']*100, 1)}%)"
        if state["total_predictions"] > 0
        else "累计验证中"
    )

    f = pred_data["forecast"]
    sr = pred_data["support_resistance"]
    lv = snapshot["levels"]
    hp = snapshot["hist_probs"]
    val = snapshot["valuation"]

    pe_str = f"`{val['pe_ttm']}x` (股债溢价 `{val['erp_pct']:+.2f}%`)" if val.get("pe_ttm") else "获取中"

    md = f"""# 📈 VOO 定投每日多周期晴雨表
> **数据基准日**：{snapshot['date']}（美股收盘）  
> **网页更新时间**：{hk_now}

---

### 一、 短中长期涨跌概率预测

- **下一交易日 (1D)**：看涨 **{f['1d']['up_prob']}%** / 看跌 {100 - f['1d']['up_prob']}% *(历史同形态 {hp['prob_1d']}%)*  
  ↳ 逻辑：{f['1d']['reason']}
- **下一周 (1W)**：看涨 **{f['1w']['up_prob']}%** / 看跌 {100 - f['1w']['up_prob']}% *(历史同形态 {hp['prob_1w']}%)*  
  ↳ 逻辑：{f['1w']['reason']}
- **下个月 (1M)**：看涨 **{f['1m']['up_prob']}%** / 看跌 {100 - f['1m']['up_prob']}% *(历史同形态 {hp['prob_1m']}%)*  
  ↳ 逻辑：{f['1m']['reason']}
- **下个季度 (1Q)**：看涨 **{f['1q']['up_prob']}%** / 看跌 {100 - f['1q']['up_prob']}% *(历史同形态 {hp['prob_1q']}%)*  
  ↳ 逻辑：{f['1q']['reason']}

> 💡 **本月定投参考**：{pred_data['dca_action']}

---

### 二、 支撑位与阻力位（压力位）简析

- **当前位置定性**：{sr['stance']}
- **🔴 上方阻力位（压力位）**：{sr['resistance_desc']}
- **🟢 下方支撑位**：{sr['support_desc']}
- **技术标尺参考**：当前标普500 **`{snapshot['sp500_close']}`** ｜ 20日线 `{lv['ma20']}` ｜ 60日线 `{lv['ma60']}` ｜ 200日年线 `{lv['ma200']}` ｜ 近60日区间 `{lv['recent_60d_low']} ~ {lv['recent_60d_high']}`

---

### 三、 估值水位、量价与宏观快照

- **标普500 / VOO 估值**：滚动市盈率 PE-TTM {pe_str} ｜ 结论：{val['valuation_note']}
- **指数与ETF报价**：S&P 500 `{snapshot['sp500_close']}` (**{snapshot['sp500_change_pct']:+.2f}%**) ｜ VOO `${snapshot['voo_close']}` (**{snapshot['voo_change_pct']:+.2f}%**) ｜ 量比 `{snapshot['vol_ratio_20d']}`
- **动量指标**：RSI(14) = `{snapshot['rsi14']}` ｜ MACD柱 = `{snapshot['macd_hist']}`
- **利率与恐慌情绪**：10Y美债 `{snapshot['us10y_yield']}%` ({snapshot['us10y_change_bp']:+.1f}bp) ｜ 3M利率 `{snapshot['fed_proxy_3m_yield']}%` ｜ VIX `{snapshot['vix_close']}` ｜ 美元 `{snapshot['dxy_close']}`

---

### 四、 系统自我检讨与模型进化（日线累计胜率：{acc_str}）

- **最新复盘结论**：{review_summary}
- **当前累计经验规则**：
"""
    for lesson in state.get("lessons", []):
        md += f"  - {lesson}\n"

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write(md)


def main():
    default_state = {
        "total_predictions": 0,
        "correct_predictions": 0,
        "weights": {
            "trend_ma": 0.25,
            "momentum_rsi_macd": 0.15,
            "valuation_erp": 0.15,
            "vix_sentiment": 0.15,
            "macro_rates_dxy": 0.20,
            "hist_base_rate": 0.10,
        },
        "lessons": ["标普500长期呈慢牛趋势，PE估值偏高时短期波动加大但不改长期复利，定投应重中长期趋势轻单日噪音。"],
    }

    logs = load_json(LOG_FILE, [])
    state = load_json(STATE_FILE, default_state)
    snapshot = fetch_market_data()

    review_summary, state = review_yesterday(snapshot, logs, state)

    if logs and logs[-1]["predict_based_on_date"] == snapshot["date"]:
        pred_data = logs[-1]
    else:
        pred_data = predict_multi_horizon(snapshot, state)
        pred_data["predict_based_on_date"] = snapshot["date"]
        logs.append(pred_data)
        logs = logs[-180:]

    save_json(LOG_FILE, logs)
    save_json(STATE_FILE, state)
    render_webpage_markdown(snapshot, pred_data, review_summary, state)


if __name__ == "__main__":
    main()
