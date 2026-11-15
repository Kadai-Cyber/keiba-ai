import streamlit as st
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import re

st.set_page_config(page_title="全競馬場対応・全自動展開予想AI", layout="wide")

# ==========================================
# 1. 全競馬場（JRA全10場＋地方）のコース特性データベース
# ==========================================
VENUE_MAP = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"
}

def get_course_profile(venue, surface, distance):
    # 各競馬場×芝/ダート×距離からコース特性を自動生成
    turf_start = False
    outer_adv = 0.0
    inner_adv = 0.0
    slope = "平坦"
    desc = f"{venue}{surface}{distance}m。"

    if venue == "東京":
        slope = "急坂(2.0m)"
        if surface == "ダート" and distance == 1600:
            turf_start = True; outer_adv = 1.5; inner_adv = -1.0
            desc += "名物の芝スタート。外枠の方が芝を長く走れるため圧倒的有利。直線が長く好位・差しが決まる。"
        elif surface == "ダート" and distance in [1300, 1400]:
            outer_adv = 0.4; inner_adv = -0.3
            desc += "ダートスタートでテンが速くなりやすい。直線501mと長く、先行勢の直後で溜めた好位・差し馬が有利。"
        elif surface == "ダート":
            desc += "スタミナと持続力が問われるタフなコース。枠順はフラット。"
        else:
            desc += "525mの超長い直線と急坂。ごまかしが効かず、中団から速い上がりを使える馬が圧倒的に有利。"

    elif venue == "中山":
        slope = "激坂(2.2m)"
        if surface == "ダート" and distance == 1200:
            turf_start = True; outer_adv = 1.2; inner_adv = -0.6
            desc += "芝スタートで外枠がダッシュを利かせやすい。テンが速く差しも届く。"
        elif surface == "ダート":
            inner_adv = 0.5
            desc += "コーナー4つの小回りダートで急坂を2回登るパワー戦。先行・好位抜け出しが圧倒的有利。"
        else:
            inner_adv = 1.0; outer_adv = -0.6
            desc += "小回り＋ゴール前の急坂。距離ロスのない内枠・先行〜好位で立ち回れる機動力タイプが有利。"

    elif venue == "京都":
        slope = "平坦(3角坂)"
        if surface == "ダート" and distance == 1400:
            turf_start = True; outer_adv = 1.0; inner_adv = -0.5
            desc += "芝スタートで外枠がスピードに乗りやすい。平坦直線で好位・先行の持続力勝負。"
        elif surface == "ダート":
            inner_adv = 0.4
            desc += "平坦ダートでスピードと先行力が活きる。4角で先団にいないと届きにくい。"
        else:
            desc += "3コーナーの坂の上り下りで加速するロングスパート戦。スムーズに加速できる好位〜差しが有利。"

    elif venue == "阪神":
        slope = "急坂(1.8m)"
        if surface == "ダート" and distance in [1400, 2000]:
            turf_start = True; outer_adv = 1.0; inner_adv = -0.5
            desc += "芝スタートで外枠有利。ゴール前に急坂があり、ハイペースになると差しが決まる。"
        else:
            desc += "ゴール前の急坂を登り切るパワーと持続力が必須。好位〜中団からの差しが活きる。"

    elif venue == "中京":
        slope = "急坂(2.0m)"
        if surface == "ダート" and distance == 1400:
            turf_start = True; outer_adv = 0.8
            desc += "芝スタート。直線が長く急坂もあるため、タフな差し・好位抜け出しが有利。"
        else:
            inner_adv = 0.5
            desc += "向正面から下り坂が続き、直線入り口に急坂があるタフな持続力コース。"

    elif venue in ["福島", "小倉", "札幌", "函館"]:
        slope = "平坦・小回り"
        if venue == "福島" and surface == "ダート" and distance == 1150:
            turf_start = True; outer_adv = 1.0
            desc += "芝スタートの超ハイペース戦。外枠からスムーズに先行・好位を取れる馬が有利。"
        else:
            inner_adv = 0.6
            desc += "スパイラルカーブと平坦直線。4コーナーで前目にいないと届かないため、先行・好位・捲りが有利。"

    elif venue == "新潟":
        slope = "平坦"
        if surface == "ダート":
            inner_adv = 0.6
            desc += "平坦で小回り感があり、圧倒的に逃げ・先行が残りやすいコース。"
        else:
            desc += "日本最長の平坦直線。最後までバテずにトップスピードを維持できる差し馬が台頭。"

    else:
        desc += "地方・小回りダートコース。前に行ける先行力と大型馬のパワーが最優先。"

    return {
        "venue": venue, "surface": surface, "distance": distance,
        "turf_start": turf_start, "outer_adv": outer_adv, "inner_adv": inner_adv,
        "slope": slope, "desc": desc
    }

# ==========================================
# 2. 文字化け完全対策済みの全自動スクレイピング関数
# ==========================================
def fetch_html_soup(url, headers):
    res = requests.get(url, headers=headers, timeout=8)
    content = res.content
    for enc in ["euc-jp", "utf-8", "cp932"]:
        try:
            text = content.decode(enc)
            if "馬名" in text or "出馬表" in text or "RaceName" in text:
                return BeautifulSoup(text, "html.parser")
        except Exception:
            continue
    return BeautifulSoup(content.decode("euc-jp", errors="replace"), "html.parser")

def fetch_race_data(url_or_id):
    match = re.search(r'(\d{12})', url_or_id)
    if not match:
        return None, None, "12桁のレースIDが見つかりません。URLまたは12桁の数字を入力してください。"
    race_id = match.group(1)

    venue_code = race_id[4:6]
    venue_name = VENUE_MAP.get(venue_code, "東京")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    is_nar = "nar.netkeiba.com" in url_or_id
    base_domain = "nar.netkeiba.com" if is_nar else "race.netkeiba.com"

    # 1. 基本の出馬表ページを取得（馬名・性齢・斤量・馬体重・コース情報）
    url_shutuba = f"https://{base_domain}/race/shutuba.html?race_id={race_id}"
    soup = fetch_html_soup(url_shutuba, headers)

    # 2. 過去走ページを取得（コーナー通過順から脚質を自動判定するため）
    url_past = f"https://{base_domain}/race/shutuba_past.html?race_id={race_id}"
    soup_past = fetch_html_soup(url_past, headers)

    title_el = soup.select_one(".RaceName")
    race_name = title_el.get_text(strip=True) if title_el else f"レースID: {race_id}"
    data01_el = soup.select_one(".RaceData01")
    race_info = data01_el.get_text(strip=True) if data01_el else ""

    # コース・距離・天候・馬場の自動抽出
    surface = "ダート" if "ダ" in race_info else "芝"
    dist_m = re.search(r'(\d{4})m', race_info)
    distance = int(dist_m.group(1)) if dist_m else 1600

    weather = "晴"
    for w in ["小雨", "雨", "曇", "晴"]:
        if w in race_info: weather = w; break

    track_cond = "良"
    for tc in ["不良", "稍重", "重", "良"]:
        if tc in race_info: track_cond = tc; break

    # 過去走ページから馬番ごとの「脚質」と「過去平均着順」を辞書化
    style_map = {}
    rank_map = {}
    for p_row in soup_past.select("tr.HorseList"):
        u_el = p_row.select_one("td[class^='Umaban']")
        if not u_el: continue
        u_num = int(re.sub(r'\D', '', u_el.get_text()) or 0)
        pass_orders, ranks = [], []
        for p_td in p_row.select("td.Past"):
            p_txt = p_td.get_text(" ", strip=True)
            # 通過順（例: 2-2-2 や 12-11-10-8）
            pm = re.search(r'\b(\d{1,2})-(\d{1,2})(?:-(\d{1,2}))?\b', p_txt)
            if pm:
                first_corner = int(pm.group(1))
                if 1 <= first_corner <= 18:
                    pass_orders.append(first_corner)
            r_el = p_td.select_one(".Num")
            if r_el and r_el.get_text(strip=True).isdigit():
                ranks.append(int(r_el.get_text(strip=True)))
        if pass_orders:
            min_p, avg_p = min(pass_orders), sum(pass_orders) / len(pass_orders)
            if min_p == 1 or avg_p <= 2.2: style_map[u_num] = "逃げ"
            elif avg_p <= 4.5: style_map[u_num] = "先行"
            elif avg_p <= 8.0: style_map[u_num] = "好位"
            elif avg_p <= 12.0: style_map[u_num] = "差し"
            else: style_map[u_num] = "追込"
        if ranks:
            rank_map[u_num] = sum(ranks) / len(ranks)

    # 単勝オッズAPIから最新オッズを取得
    odds_map = {}
    try:
        api_url = f"https://{base_domain}/api/api_get_jra_odds.html?race_id={race_id}&type=1"
        odds_json = requests.get(api_url, headers=headers, timeout=4).json()
        if "data" in odds_json and "odds" in odds_json["data"] and "1" in odds_json["data"]["odds"]:
            for u_str, val in odds_json["data"]["odds"]["1"].items():
                if val[0] and str(val[0]).replace('.', '').isdigit():
                    odds_map[int(u_str)] = float(val[0])
    except Exception:
        pass

    rows = soup.select("tr.HorseList")
    if not rows:
        return None, None, "出馬表の行が見つかりませんでした。"

    data = []
    for row in rows:
        waku_el = row.select_one("td[class^='Waku']")
        umaban_el = row.select_one("td[class^='Umaban']")
        if not waku_el or not umaban_el: continue
        w_str = re.sub(r'\D', '', waku_el.get_text())
        u_str = re.sub(r'\D', '', umaban_el.get_text())
        if not u_str: continue
        waku = int(w_str) if w_str else 1
        umaban = int(u_str)

        # 馬名
        name_el = row.select_one(".HorseName a") or row.select_one(".HorseInfo a")
        name = name_el.get_text(strip=True) if name_el else f"馬{umaban}"

        # 性齢
        barei_el = row.select_one("td.Barei")
        barei_txt = barei_el.get_text(strip=True) if barei_el else row.get_text()
        sex_m = re.search(r'(牡|牝|セ)', barei_txt)
        sex = sex_m.group(1) if sex_m else "牡"

        # 斤量（▲53.0 なども正確に取得）
        kinryo = 56.0
        for td in row.select("td"):
            t_txt = td.get_text(strip=True)
            km = re.search(r'^[▲△☆◇★]?(4[8-9]|5[0-9]|6[0-2])\.\d$', t_txt)
            if km:
                kinryo = float(re.search(r'\d+\.\d', t_txt).group(0))
                break

        # 馬体重(増減)
        weight_el = row.select_one("td.Weight")
        weight, diff = 480, 0
        if weight_el:
            wm = re.search(r'(\d{3})\(([\+\-]?\d+)\)', weight_el.get_text(strip=True))
            if wm:
                weight = int(wm.group(1))
                diff = int(wm.group(2))

        # オッズ
        odds = odds_map.get(umaban, 0.0)
        if odds == 0.0:
            pop_el = row.select_one("td.Popular") or row.select_one("span[id^='odds-']")
            if pop_el:
                om = re.search(r'\d+\.\d+', pop_el.get_text(strip=True))
                if om: odds = float(om.group(0))
        if odds <= 1.0: odds = 20.0

        # 脚質（未勝利・新馬などでデータがない場合は枠やオッズからバランス良く初期配置）
        style = style_map.get(umaban, "好位" if odds <= 15.0 else "差し")

        # 地力スコア（オッズと過去平均着順から算出）
        base_power = int(np.clip(90 - np.log10(max(odds, 1.1)) * 12, 66, 90))
        if umaban in rank_map:
            avg_r = rank_map[umaban]
            if avg_r <= 2.5: base_power = min(92, base_power + 3)
            elif avg_r >= 9.0: base_power = max(65, base_power - 2)

        heavy_apt = 4 if weight >= 496 else (2 if weight <= 436 else 3)

        data.append({
            "枠": waku, "馬番": umaban, "馬名": name, "性": sex,
            "斤量": kinryo, "馬体重": weight, "増減": diff,
            "オッズ": odds, "脚質": style, "地力": base_power, "道悪適性": heavy_apt
        })

    meta = {
        "race_name": race_name, "venue": venue_name if not is_nar else "地方・他",
        "surface": surface, "distance": distance,
        "weather": weather, "track_cond": track_cond, "raw_info": race_info
    }
    return pd.DataFrame(data), meta, f"✅ 「{venue_name} / {race_name}」({race_info}) の全{len(data)}頭データを正確に取得しました！"

# ==========================================
# 3. 展開シミュレーション＆モンテカルロ計算
# ==========================================
def run_simulation(df, venue, surface, distance, track_cond, weather, track_bias, n_sim=10000):
    profile = get_course_profile(venue, surface, distance)
    df_calc = df.copy()
    n_horses = len(df_calc)
    n_escape = sum(df_calc["脚質"] == "逃げ")
    n_lead = sum(df_calc["脚質"] == "先行")
    front_ratio = (n_escape * 1.8 + n_lead * 1.0) / max(n_horses, 1)

    if n_escape >= 2 or front_ratio >= 0.40 or distance <= 1400:
        pace_type = "ハイ〜ミドルペース（前が流れやすく好位・差し有利）"
        pace_val = 0.8 if n_escape >= 2 else 0.4
    elif n_escape == 0 and front_ratio <= 0.20:
        pace_type = "スローペース（前残り・逃げ＆先行有利）"
        pace_val = -1.0
    else:
        pace_type = "ミドルペース（好位抜け出し・中団差し有利）"
        pace_val = 0.2

    scores, reasons = [], []
    for idx, row in df_calc.iterrows():
        score = float(row["地力"])
        r_text = []
        waku = row["枠"]

        if profile["turf_start"]:
            waku_bonus = (waku - 4.5) * profile["outer_adv"] * 0.6
            if waku >= 7: r_text.append("芝スタート外枠恩恵◎")
            elif waku <= 2: r_text.append("内枠包まれ注意")
        else:
            waku_bonus = (waku - 4.5) * 0.3 * profile["outer_adv"] - (waku - 4.5) * 0.3 * profile["inner_adv"]
            if profile["inner_adv"] >= 0.8 and waku <= 3:
                r_text.append("小回り内枠ロスなし◎")

        if track_bias == "外伸び（内荒れ）" and waku >= 6:
            waku_bonus += 2.0; r_text.append("馬場の良い外枠")
        elif track_bias == "内伸び（イン有利）" and waku <= 3:
            waku_bonus += 2.0; r_text.append("イン有利バイアス◎")
        score += waku_bonus

        weight, diff = row["馬体重"], row["増減"]
        if track_cond in ["稍重", "重", "不良"] or weather in ["雨", "小雨"]:
            if surface == "芝":
                power_bonus = (weight - 470) * 0.05 + (row["道悪適性"] - 3) * 2.5
                score += power_bonus
                if weight >= 495 and row["道悪適性"] >= 4: r_text.append(f"道悪パワー◎({weight}kg)")
                elif weight <= 435: r_text.append(f"道悪の軽量馬懸念({weight}kg)")
            else:
                if row["脚質"] in ["逃げ", "先行", "好位"]:
                    score += 1.5; r_text.append("湿った高速ダート前有利")
        else:
            if surface == "ダート" and weight >= 500:
                score += 1.2; r_text.append(f"良ダート大型馬パワー({weight}kg)")

        if diff <= -10: score -= 2.5; r_text.append(f"大幅馬体減({diff}kg)")
        elif diff >= 12: score -= 1.2; r_text.append(f"大幅馬体増(+{diff}kg)")

        load_ratio = row["斤量"] / max(weight, 400)
        score += (0.1166 - load_ratio) * 220
        if row["斤量"] <= 54.0: r_text.append(f"軽斤量恩恵({row['斤量']}kg)")

        style = row["脚質"]
        if pace_val >= 0.5:
            if style == "逃げ": score -= 2.5; r_text.append("同型多く目標にされる")
            elif style == "先行": score += 0.5
            elif style == "好位": score += 2.5; r_text.append("先行勢の直後で展開絶好")
            elif style == "差し": score += 2.5; r_text.append("ペース流れて差し届く")
            elif style == "追込": score += 1.0
        elif pace_val < -0.5:
            if style == "逃げ": score += 3.5; r_text.append("スロー逃げ残り濃厚")
            elif style == "先行": score += 2.5; r_text.append("スロー先行有利")
            elif style == "好位": score += 1.5
            elif style == "差し": score -= 1.5
            elif style == "追込": score -= 3.0; r_text.append("スロー後方届かず")
        else:
            if style == "好位": score += 2.5; r_text.append("好位抜け出し絶好")
            elif style == "先行": score += 1.8; r_text.append("先行粘り込み")
            elif style == "差し": score += 1.5; r_text.append("中団から確実な末脚")

        scores.append(score)
        reasons.append(" / ".join(r_text) if r_text else "標準的な展開・条件")

    df_calc["総合展開指数"] = np.round(scores, 1)
    df_calc["展開評価コメント"] = reasons

    sim_matrix = np.zeros((n_sim, n_horses))
    for i, (_, row) in enumerate(df_calc.iterrows()):
        std_dev = 4.2 if row["脚質"] in ["差し", "追込"] else 3.5
        sim_matrix[:, i] = np.random.normal(loc=row["総合展開指数"], scale=std_dev, size=n_sim)

    ranks = np.argsort(-sim_matrix, axis=1)
    win_counts = np.zeros(n_horses)
    top3_counts = np.zeros(n_horses)
    for s in range(n_sim):
        win_counts[ranks[s, 0]] += 1
        top3_counts[ranks[s, :3]] += 1

    df_calc["勝率(%)"] = np.round(win_counts / n_sim * 100, 1)
    df_calc["複勝率(%)"] = np.round(top3_counts / n_sim * 100, 1)
    df_calc["妙味スコア"] = np.round(df_calc["複勝率(%)"] * np.sqrt(df_calc["オッズ"]) / 10, 1)

    df_calc = df_calc.sort_values(by="総合展開指数", ascending=False).reset_index(drop=True)
    marks = ["◎", "◯", "▲", "☆", "△", "△", "△"] + ["無"] * max(0, n_horses - 7)
    df_calc.insert(0, "印", marks[:n_horses])
    return df_calc, pace_type, profile

# ==========================================
# 4. アプリ画面（UI）
# ==========================================
st.title("🏇 全競馬場対応・全自動データ収集＆展開予想AI")

if "current_df" not in st.session_state:
    st.session_state["current_df"] = pd.DataFrame([
        {"枠": 2, "馬番": 3, "馬名": "コスモツクヨミ", "性": "牡", "斤量": 56.0, "馬体重": 486, "増減": -4, "オッズ": 3.0, "脚質": "先行", "地力": 84, "道悪適性": 3},
        {"枠": 4, "馬番": 7, "馬名": "オーケーエース", "性": "牡", "斤量": 56.0, "馬体重": 466, "増減": 2, "オッズ": 1.9, "脚質": "好位", "地力": 87, "道悪適性": 3},
        {"枠": 4, "馬番": 8, "馬名": "キュータンチャン", "性": "牝", "斤量": 56.0, "馬体重": 530, "増減": 10, "オッズ": 21.4, "脚質": "先行", "地力": 76, "道悪適性": 4},
        {"枠": 5, "馬番": 9, "馬名": "コールレスポンス", "性": "牡", "斤量": 56.0, "馬体重": 506, "増減": 2, "オッズ": 19.2, "脚質": "差し", "地力": 77, "道悪適性": 4},
    ])
    st.session_state["venue"] = "東京"
    st.session_state["surface"] = "ダート"
    st.session_state["distance"] = 1400
    st.session_state["weather"] = "曇"
    st.session_state["track_cond"] = "良"

st.subheader("🌐 1. レースデータの自動取得（JRA全10場・全レース対応）")
col_u1, col_u2 = st.columns([3, 1])
with col_u1:
    race_input = st.text_input("netkeibaの「出馬表URL」または「12桁のレースID」を貼り付け", value="https://race.netkeiba.com/race/shutuba.html?race_id=202605050401")
with col_u2:
    st.write("")
    st.write("")
    if st.button("📥 データ全自動取得", use_container_width=True):
        with st.spinner("文字化け対策済エンジンで出馬表・馬体重・脚質を解析中..."):
            fetched_df, meta, msg = fetch_race_data(race_input)
            if fetched_df is not None and not fetched_df.empty:
                st.session_state["current_df"] = fetched_df
                st.session_state["venue"] = meta["venue"]
                st.session_state["surface"] = meta["surface"]
                st.session_state["distance"] = meta["distance"]
                st.session_state["weather"] = meta["weather"]
                st.session_state["track_cond"] = meta["track_cond"]
                st.success(msg)
            else:
                st.error(msg)

with st.sidebar:
    st.header("⚙️ レース条件（URLから自動設定）")
    venues = ["札幌", "函館", "福島", "新潟", "東京", "中山", "中京", "京都", "阪神", "小倉", "地方・他"]
    v_idx = venues.index(st.session_state["venue"]) if st.session_state["venue"] in venues else 4
    venue = st.selectbox("開催競馬場", venues, index=v_idx)

    s_idx = 0 if st.session_state["surface"] == "芝" else 1
    surface = st.selectbox("芝 / ダート", ["芝", "ダート"], index=s_idx)

    distance = st.number_input("距離 (m)", min_value=800, max_value=3600, value=int(st.session_state["distance"]), step=100)

    w_list = ["晴", "曇", "小雨", "雨"]
    w_idx = w_list.index(st.session_state["weather"]) if st.session_state["weather"] in w_list else 0
    weather = st.selectbox("天候", w_list, index=w_idx)

    tc_list = ["良", "稍重", "重", "不良"]
    tc_idx = tc_list.index(st.session_state["track_cond"]) if st.session_state["track_cond"] in tc_list else 0
    track_cond = st.selectbox("馬場状態", tc_list, index=tc_idx)

    track_bias = st.radio("当日の馬場バイアス", ["フラット", "外伸び（内荒れ）", "内伸び（イン有利）"], index=0)

    prof = get_course_profile(venue, surface, distance)
    st.info(f"**【{venue}{surface}{distance}mの特徴】**\n{prof['desc']}")

st.subheader("📋 2. 自動取得された出馬表データ（クリックで微調整も可能）")
edited_df = st.data_editor(
    st.session_state["current_df"],
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "脚質": st.column_config.SelectboxColumn("脚質", options=["逃げ", "先行", "好位", "差し", "追込"], required=True),
        "性": st.column_config.SelectboxColumn("性", options=["牡", "牝", "セ"], required=True),
    }
)

if st.button("🚀 この条件で展開シミュレーション＆買い目算出（10,000回試行）", type="primary", use_container_width=True):
    if len(edited_df) >= 3:
        result_df, pace_type, profile = run_simulation(edited_df, venue, surface, distance, track_cond, weather, track_bias)
        st.divider()
        st.subheader(f"📊 AI展開予想：{venue}{surface}{distance}m（{weather}・{track_cond}）")
        st.markdown(f"**予想ペース：{pace_type}** ｜ 直線形状：{profile['slope']}")
        st.dataframe(result_df, use_container_width=True, hide_index=True)

        h, t, a = result_df.iloc[0], result_df.iloc[1], result_df.iloc[2]
        st.subheader("🎫 推奨買い目（ワイド ＆ 三連複フォーメーション）")
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown("#### 🎯 ワイド推奨")
            st.write(f"**軸馬：◎ {h['馬番']}番 {h['馬名']}**（複勝率 {h['複勝率(%)']}%）")
            st.write(f"・本線：**{h['馬番']} － {t['馬番']}** （{t['馬名']}）")
            st.write(f"・本線：**{h['馬番']} － {a['馬番']}** （{a['馬名']}）")
            if len(result_df) >= 4:
                renka = result_df.iloc[3:min(8, len(result_df))]
                hole = renka.sort_values(by="妙味スコア", ascending=False).iloc[0]
                st.write(f"・妙味穴：**{h['馬番']} － {hole['馬番']}** （{hole['馬名']}：単勝{hole['オッズ']}倍）")
        with col_b2:
            st.markdown("#### 🔥 三連複フォーメーション")
            r_nums = [str(r['馬番']) for _, r in result_df.iloc[1:min(7, len(result_df))].iterrows()]
            sec_nums = [str(r['馬番']) for _, r in result_df.iloc[1:min(4, len(result_df))].iterrows()]
            st.write(f"・**1列目（軸）**：**{h['馬番']}**")
            st.write(f"・**2列目（相手本線）**：**{', '.join(sec_nums)}**")
            st.write(f"・**3列目（ヒモ）**：**{', '.join(r_nums)}**")
