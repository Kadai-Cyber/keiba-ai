import json
import os
import re
import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup

st.set_page_config(page_title="全競馬場対応・コース別自己学習AI", layout="wide")

# ==========================================
# 0. コース別学習データ・履歴管理
# ==========================================
COURSE_LEARNING_FILE = "course_learning.json"
HISTORY_FILE = "race_history.csv"

DEFAULT_WEIGHTS = {
    "power_score": 1.0,   # 地力・過去走
    "jockey_score": 1.0,  # 騎手戦績・特徴
    "waku_score": 1.0,    # 枠順・馬場バイアス
    "cond_score": 1.0,    # 馬場適性・馬体重・斤量
    "pace_score": 1.0,    # ペース・脚質展開
}

WEIGHT_LABELS = {
    "power_score": "地力・過去走",
    "jockey_score": "騎手戦績・特徴",
    "waku_score": "枠順・バイアス",
    "cond_score": "馬場・馬体重・斤量",
    "pace_score": "ペース・脚質展開",
}

def make_course_key(venue: str, surface: str) -> str:
    return f"{venue}_{surface}"

def load_all_learning() -> dict:
    if os.path.exists(COURSE_LEARNING_FILE):
        try:
            with open(COURSE_LEARNING_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def save_all_learning(data: dict):
    with open(COURSE_LEARNING_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def get_course_learning(venue: str, surface: str) -> dict:
    all_data = load_all_learning()
    key = make_course_key(venue, surface)
    if key in all_data:
        entry = all_data[key]
        entry.setdefault("weights", DEFAULT_WEIGHTS.copy())
        entry.setdefault("front_bias", 0.0)      # 正: 前残り傾向 / 負: 差し傾向
        entry.setdefault("learned_races", 0)
        entry.setdefault("avg_last3f", None)
        entry.setdefault("time_records", {})     # 距離別の好走タイム平均(秒)
        return entry
    return {
        "weights": DEFAULT_WEIGHTS.copy(),
        "front_bias": 0.0,
        "learned_races": 0,
        "avg_last3f": None,
        "time_records": {},
    }

def time_str_to_sec(t_str: str):
    """'1:24.5' や '58.9' を秒(float)に変換"""
    t_str = str(t_str).strip()
    m = re.match(r"(\d+):(\d+\.\d+)", t_str)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    m2 = re.match(r"(\d+\.\d+)", t_str)
    if m2:
        return float(m2.group(1))
    return None

def sec_to_time_str(sec: float) -> str:
    mins = int(sec // 60)
    rem = sec % 60
    return f"{mins}:{rem:04.1f}" if mins > 0 else f"{rem:.1f}"

def save_prediction_log(meta: dict, df_res: pd.DataFrame):
    cols_to_save = [
        "馬番", "馬名", "騎手", "脚質", "オッズ", "人気",
        "power_score", "jockey_score", "waku_score", "cond_score", "pace_score",
        "総合展開指数", "勝率(%)", "複勝率(%)", "単勝期待値(%)"
    ]
    existing_cols = [c for c in cols_to_save if c in df_res.columns]
    log_df = df_res[existing_cols].copy()
    log_df.insert(0, "is_nar", bool(meta.get("is_nar", False)))
    log_df.insert(0, "distance", int(meta.get("distance", 1600)))
    log_df.insert(0, "surface", meta.get("surface", "芝"))
    log_df.insert(0, "venue", meta.get("venue", "東京"))
    log_df.insert(0, "race_name", meta.get("race_name", "不明"))
    log_df.insert(0, "race_id", str(meta.get("race_id", "")))
    log_df["actual_rank"] = np.nan
    log_df["finish_time"] = ""
    log_df["last_3f"] = np.nan
    log_df["passing_order"] = ""

    if os.path.exists(HISTORY_FILE):
        old_df = pd.read_csv(HISTORY_FILE, dtype={"race_id": str})
        old_df = old_df[old_df["race_id"] != str(meta.get("race_id", ""))]
        combined = pd.concat([old_df, log_df], ignore_index=True)
    else:
        combined = log_df

    combined.to_csv(HISTORY_FILE, index=False, encoding="utf-8-sig")

# ==========================================
# 1. 騎手の戦績ランク＆レース運び特徴データベース
# ==========================================
JOCKEY_PROFILES = {
    "ルメール": {"rank": 3.0, "styles": ["好位", "差し"], "venues": ["東京", "京都", "新潟"], "tags": ["dirt_master"], "desc": "戦績S・万能好位差し"},
    "川田": {"rank": 3.0, "styles": ["先行", "好位"], "venues": ["東京", "京都", "中京", "阪神"], "tags": ["dirt_master"], "desc": "戦績S・先行好位抜け出し◎"},
    "戸崎圭": {"rank": 2.5, "styles": ["先行", "好位"], "venues": ["東京", "中山"], "tags": ["dirt_master"], "desc": "戦績S・東京ダート＆好位◎"},
    "横山武": {"rank": 2.3, "styles": ["逃げ", "先行", "好位"], "venues": ["中山", "札幌", "函館", "東京"], "tags": ["pace_master"], "desc": "戦績A+・積極先行捲り◎"},
    "坂井": {"rank": 2.5, "styles": ["逃げ", "先行"], "venues": ["京都", "阪神", "中京", "東京"], "tags": ["dirt_master", "pace_master"], "desc": "戦績S・逃げ先行＆ダート◎"},
    "松山": {"rank": 2.2, "styles": ["先行", "好位"], "venues": ["京都", "阪神", "中京"], "tags": ["dirt_master"], "desc": "戦績A+・関西好位安定"},
    "武豊": {"rank": 2.2, "styles": ["逃げ", "差し"], "venues": ["京都", "東京", "阪神"], "tags": ["pace_master"], "desc": "戦績A+・逃げペース配分◎"},
    "Cデムーロ": {"rank": 2.8, "styles": ["好位", "差し"], "venues": ["京都", "東京", "阪神"], "tags": ["heavy_power"], "desc": "戦績S・外差し＆道悪剛腕"},
    "モレイラ": {"rank": 3.0, "styles": ["好位", "差し", "先行"], "venues": ["東京", "中山", "京都", "阪神"], "tags": ["heavy_power", "inner_magic"], "desc": "戦績S・マジックマン万能"},
    "ムーア": {"rank": 2.8, "styles": ["好位", "差し"], "venues": ["東京", "京都"], "tags": ["heavy_power"], "desc": "戦績S・剛腕持続力◎"},
    "マーカンド": {"rank": 2.2, "styles": ["好位", "差し"], "venues": ["東京", "京都"], "tags": ["heavy_power"], "desc": "戦績A+・道悪＆パワー型◎"},
    "プーシャン": {"rank": 2.0, "styles": ["好位", "差し"], "venues": ["東京", "京都"], "tags": ["heavy_power"], "desc": "戦績A・丁寧な好位差し"},
    "岩田望": {"rank": 2.0, "styles": ["先行", "好位", "差し"], "venues": ["京都", "阪神", "中京"], "tags": ["inner_magic"], "desc": "戦績A・イン捌き＆好位◎"},
    "岩田康": {"rank": 1.6, "styles": ["差し", "好位"], "venues": ["阪神", "京都", "東京"], "tags": ["inner_magic", "heavy_power"], "desc": "戦績A-・イン突き＆道悪の鬼"},
    "鮫島駿": {"rank": 1.8, "styles": ["先行", "好位"], "venues": ["小倉", "中京", "京都"], "tags": [], "desc": "戦績A-・堅実な先行好位"},
    "西村淳": {"rank": 1.8, "styles": ["逃げ", "先行"], "venues": ["中京", "小倉", "福島", "京都"], "tags": ["pace_master"], "desc": "戦績A-・小回り先行◎"},
    "丹内": {"rank": 1.8, "styles": ["先行", "好位"], "venues": ["札幌", "函館", "福島", "新潟"], "tags": ["inner_magic"], "desc": "戦績A-・ローカル＆小回り巧者"},
    "菅原明": {"rank": 1.7, "styles": ["差し", "好位"], "venues": ["東京", "中山"], "tags": [], "desc": "戦績A-・直線差し◎"},
    "佐々木": {"rank": 1.8, "styles": ["逃げ", "先行", "好位"], "venues": ["函館", "札幌", "東京", "中山"], "tags": [], "desc": "戦績A-・勢いある先行好位"},
    "横山和": {"rank": 1.7, "styles": ["逃げ", "先行"], "venues": ["中山", "札幌", "函館"], "tags": ["pace_master"], "desc": "戦績A-・思い切った逃げ先行"},
    "横山典": {"rank": 1.5, "styles": ["逃げ", "追込"], "venues": ["東京", "中山"], "tags": ["pace_master", "wild"], "desc": "戦績B+・極端な逃げorポツン一発"},
    "田辺": {"rank": 1.5, "styles": ["差し", "追込"], "venues": ["東京", "中山"], "tags": ["wild"], "desc": "戦績B+・東京差し＆穴演出"},
    "三浦": {"rank": 1.5, "styles": ["先行", "好位"], "venues": ["東京", "中山"], "tags": ["dirt_master"], "desc": "戦績B+・関東ダート先行◎"},
    "津村": {"rank": 1.5, "styles": ["先行", "好位"], "venues": ["東京", "新潟", "中山"], "tags": [], "desc": "戦績B+・関東圏好位安定"},
    "Mデムーロ": {"rank": 1.5, "styles": ["差し", "追込"], "venues": ["東京", "京都", "阪神"], "tags": ["heavy_power"], "desc": "戦績B+・外差し＆捲り"},
    "池添": {"rank": 1.5, "styles": ["差し", "好位"], "venues": ["京都", "阪神"], "tags": ["wild"], "desc": "戦績B+・重賞＆大舞台勝負強い"},
    "北村友": {"rank": 1.5, "styles": ["好位", "差し"], "venues": ["京都", "阪神"], "tags": [], "desc": "戦績B+・丁寧な折り合い"},
    "浜中": {"rank": 1.4, "styles": ["先行", "好位"], "venues": ["京都", "阪神", "小倉"], "tags": [], "desc": "戦績B+・関西先行好位"},
    "団野": {"rank": 1.5, "styles": ["差し", "好位"], "venues": ["京都", "中京", "阪神"], "tags": [], "desc": "戦績B+・思い切りの良い差し"},
    "内田博": {"rank": 1.0, "styles": ["逃げ", "先行"], "venues": ["東京", "中山"], "tags": ["dirt_master", "heavy_power"], "desc": "戦績B・パワー型ダート先行"},
    "石橋脩": {"rank": 1.2, "styles": ["好位", "差し"], "venues": ["東京", "中山"], "tags": [], "desc": "戦績B・東京中距離好位"},
    "大野": {"rank": 1.2, "styles": ["差し", "追込"], "venues": ["東京", "新潟"], "tags": [], "desc": "戦績B・直線追い込み"},
    "田口": {"rank": 1.2, "styles": ["逃げ", "先行"], "venues": ["京都", "小倉", "中京"], "tags": [], "desc": "戦績B・若手積極先行"},
}

def get_jockey_info(jockey_name):
    clean_name = re.sub(r'[▲△☆◇★\s]', '', str(jockey_name))
    for key, val in JOCKEY_PROFILES.items():
        if key in clean_name:
            return val
    return {"rank": 0.5, "styles": [], "venues": [], "tags": [], "desc": "標準騎手"}

# ==========================================
# 2. 全競馬場（JRA全10場＋地方）のコース特性
# ==========================================
VENUE_MAP = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"
}

def get_course_profile(venue, surface, distance):
    turf_start, outer_adv, inner_adv, slope = False, 0.0, 0.0, "平坦"
    desc = f"{venue}{surface}{distance}m。"
    if venue == "東京":
        slope = "急坂(2.0m)"
        if surface == "ダート" and distance == 1600:
            turf_start, outer_adv, inner_adv = True, 1.5, -1.0
            desc += "名物の芝スタート。外枠が芝を長く走れ圧倒的有利。直線が長く好位・差しが決まる。"
        elif surface == "ダート" and distance in [1300, 1400]:
            outer_adv, inner_adv = 0.4, -0.3
            desc += "ダートスタートでテンが速くなりやすい。直線501mと長く、好位・差し馬が有利。"
        elif surface == "ダート":
            desc += "スタミナと持続力が問われるタフなコース。枠順はフラット。"
        else:
            desc += "525mの超長い直線と急坂。中団から速い上がりを使える馬が圧倒的に有利。"
    elif venue == "中山":
        slope = "激坂(2.2m)"
        if surface == "ダート" and distance == 1200:
            turf_start, outer_adv, inner_adv = True, 1.2, -0.6
            desc += "芝スタートで外枠がダッシュを利かせやすい。テンが速く差しも届く。"
        else:
            inner_adv, outer_adv = 1.0, -0.5
            desc += "小回り＋ゴール前の急坂。距離ロスのない内枠・先行〜好位が圧倒的有利。"
    elif venue == "京都":
        slope = "平坦(3角坂)"
        if surface == "ダート" and distance == 1400:
            turf_start, outer_adv, inner_adv = True, 1.0, -0.5
            desc += "芝スタートで外枠がスピードに乗りやすい。平坦直線で好位・先行の持続力勝負。"
        else:
            desc += "3コーナーの坂の上り下りで加速するロングスパート戦。好位〜差しが有利。"
    elif venue == "阪神":
        slope = "急坂(1.8m)"
        if surface == "ダート" and distance in [1400, 2000]:
            turf_start, outer_adv, inner_adv = True, 1.0, -0.5
            desc += "芝スタートで外枠有利。ゴール前に急坂があり、ハイペースになると差しが決まる。"
        else:
            desc += "ゴール前の急坂を登り切るパワーと持続力が必須。好位〜中団からの差しが活きる。"
    elif venue == "中京":
        slope = "急坂(2.0m)"
        if surface == "ダート" and distance == 1400:
            turf_start, outer_adv = True, 0.8
            desc += "芝スタート。直線が長く急坂もあるため、タフな差し・好位抜け出しが有利。"
        else:
            inner_adv = 0.5
            desc += "向正面から下り坂が続き、直線入り口に急坂があるタフな持続力コース。"
    elif venue in ["福島", "小倉", "札幌", "函館"]:
        slope = "平坦・小回り"
        if venue == "福島" and surface == "ダート" and distance == 1150:
            turf_start, outer_adv = True, 1.0
            desc += "芝スタートの超ハイペース戦。外枠からスムーズに先行・好位を取れる馬が有利。"
        else:
            inner_adv = 0.6
            desc += "スパイラルカーブと平坦直線。4コーナーで前目にいないと届かないため先行・好位が有利。"
    elif venue == "新潟":
        slope = "平坦"
        if surface == "ダート":
            inner_adv = 0.6
            desc += "平坦で小回り感があり、圧倒的に逃げ・先行が残りやすいコース。"
        else:
            desc += "日本最長の平坦直線。最後までトップスピードを維持できる差し馬が台頭。"
    else:
        desc += "地方・小回りダートコース。前に行ける先行力と大型馬のパワーが最優先。"

    return {
        "venue": venue, "surface": surface, "distance": distance,
        "turf_start": turf_start, "outer_adv": outer_adv, "inner_adv": inner_adv,
        "slope": slope, "desc": desc
    }

# ==========================================
# 3. スクレイピング関数（出馬表＆レース結果）
# ==========================================
def fetch_html_soup(url, headers):
    res = requests.get(url, headers=headers, timeout=8)
    content = res.content
    for enc in ["euc-jp", "utf-8", "cp932"]:
        try:
            text = content.decode(enc)
            if "馬名" in text or "出馬表" in text or "RaceName" in text or "着順" in text:
                return BeautifulSoup(text, "html.parser")
        except Exception:
            continue
    return BeautifulSoup(content.decode("euc-jp", errors="replace"), "html.parser")

def fetch_race_data(url_or_id):
    match = re.search(r'(\d{12})', url_or_id)
    if not match:
        return None, None, "12桁のレースIDが見つかりません。URLまたは12桁の数字を入力してください。"
    race_id = match.group(1)
    venue_name = VENUE_MAP.get(race_id[4:6], "東京")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    is_nar = "nar.netkeiba.com" in url_or_id
    base_domain = "nar.netkeiba.com" if is_nar else "race.netkeiba.com"

    soup = fetch_html_soup(f"https://{base_domain}/race/shutuba.html?race_id={race_id}", headers)
    soup_past = fetch_html_soup(f"https://{base_domain}/race/shutuba_past.html?race_id={race_id}", headers)

    title_el = soup.select_one(".RaceName")
    race_name = title_el.get_text(strip=True) if title_el else f"レースID: {race_id}"
    data01_el = soup.select_one(".RaceData01")
    data02_el = soup.select_one(".RaceData02")
    race_info = data01_el.get_text(" ", strip=True) if data01_el else ""
    race_sub_info = data02_el.get_text(" ", strip=True) if data02_el else ""

    surface = "ダート" if "ダ" in race_info else "芝"
    dist_m = re.search(r'(\d{4})m', race_info)
    distance = int(dist_m.group(1)) if dist_m else 1600

    time_m = re.search(r'(\d{1,2}:\d{2})発走', race_info)
    start_time = time_m.group(1) if time_m else "不明"
    turn_m = re.search(r'\((右|左|直線)', race_info)
    turn_dir = turn_m.group(1) if turn_m else "不明"

    weather = next((w for w in ["小雨", "雨", "曇", "晴"] if w in race_info), "晴")
    track_cond = next((tc for tc in ["不良", "稍重", "重", "良"] if tc in race_info), "良")

    style_map, rank_map = {}, {}
    for p_row in soup_past.select("tr.HorseList"):
        u_el = p_row.select_one("td[class^='Umaban']")
        if not u_el:
            continue
        u_num = int(re.sub(r'\D', '', u_el.get_text()) or 0)
        pass_orders, ranks = [], []
        for p_td in p_row.select("td.Past"):
            pm = re.search(r'\b(\d{1,2})-(\d{1,2})(?:-(\d{1,2}))?\b', p_td.get_text(" ", strip=True))
            if pm and 1 <= int(pm.group(1)) <= 18:
                pass_orders.append(int(pm.group(1)))
            r_el = p_td.select_one(".Num")
            if r_el and r_el.get_text(strip=True).isdigit():
                ranks.append(int(r_el.get_text(strip=True)))
        if pass_orders:
            min_p, avg_p = min(pass_orders), sum(pass_orders) / len(pass_orders)
            if min_p == 1 or avg_p <= 2.2:
                style_map[u_num] = "逃げ"
            elif avg_p <= 4.5:
                style_map[u_num] = "先行"
            elif avg_p <= 8.0:
                style_map[u_num] = "好位"
            elif avg_p <= 12.0:
                style_map[u_num] = "差し"
            else:
                style_map[u_num] = "追込"
        if ranks:
            rank_map[u_num] = sum(ranks) / len(ranks)

    odds_map, pop_map = {}, {}
    try:
        odds_json = requests.get(
            f"https://{base_domain}/api/api_get_jra_odds.html?race_id={race_id}&type=1",
            headers=headers, timeout=4
        ).json()
        if "data" in odds_json and "odds" in odds_json["data"] and "1" in odds_json["data"]["odds"]:
            for u_str, val in odds_json["data"]["odds"]["1"].items():
                if val and val[0] and str(val[0]).replace('.', '').isdigit():
                    odds_map[int(u_str)] = float(val[0])
                if len(val) >= 3 and str(val[2]).isdigit():
                    pop_map[int(u_str)] = int(val[2])
    except Exception:
        pass

    rows = soup.select("tr.HorseList")
    if not rows:
        return None, None, "出馬表の行が見つかりませんでした。"

    data = []
    for row in rows:
        waku_el, umaban_el = row.select_one("td[class^='Waku']"), row.select_one("td[class^='Umaban']")
        if not waku_el or not umaban_el:
            continue
        u_str = re.sub(r'\D', '', umaban_el.get_text())
        if not u_str:
            continue
        waku = int(re.sub(r'\D', '', waku_el.get_text()) or 1)
        umaban = int(u_str)

        name_el = row.select_one(".HorseName a") or row.select_one(".HorseInfo a")
        name = name_el.get_text(strip=True) if name_el else f"馬{umaban}"

        jockey_el = row.select_one("td.Jockey a") or row.select_one("td.Jockey")
        jockey = jockey_el.get_text(strip=True) if jockey_el else "不明"

        barei_el = row.select_one("td.Barei")
        barei_txt = barei_el.get_text(strip=True) if barei_el else row.get_text()
        sex_m = re.search(r'(牡|牝|セ)(\d+)', barei_txt)
        sex = sex_m.group(1) if sex_m else "牡"
        age = int(sex_m.group(2)) if sex_m else 4

        kinryo = 56.0
        for td in row.select("td"):
            t_txt = td.get_text(strip=True)
            if re.search(r'^[▲△☆◇★]?(4[8-9]|5[0-9]|6[0-2])\.\d$', t_txt):
                kinryo = float(re.search(r'\d+\.\d', t_txt).group(0))
                break

        weight_el = row.select_one("td.Weight")
        weight, diff = 480, 0
        if weight_el:
            wm = re.search(r'(\d{3})\(([\+\-]?\d+)\)', weight_el.get_text(strip=True))
            if wm:
                weight, diff = int(wm.group(1)), int(wm.group(2))

        odds = odds_map.get(umaban, 0.0)
        if odds == 0.0:
            pop_el = row.select_one("td.Popular") or row.select_one("span[id^='odds-']")
            if pop_el:
                om = re.search(r'\d+\.\d+', pop_el.get_text(strip=True))
                if om:
                    odds = float(om.group(0))
        if odds <= 1.0:
            odds = 20.0

        pop = pop_map.get(umaban, 0)
        style = style_map.get(umaban, "好位" if odds <= 15.0 else "差し")
        base_power = int(np.clip(90 - np.log10(max(odds, 1.1)) * 12, 66, 90))
        if umaban in rank_map:
            if rank_map[umaban] <= 2.5:
                base_power = min(92, base_power + 3)
            elif rank_map[umaban] >= 9.0:
                base_power = max(65, base_power - 2)

        heavy_apt = 4 if weight >= 496 else (2 if weight <= 436 else 3)

        data.append({
            "枠": waku, "馬番": umaban, "馬名": name, "騎手": jockey,
            "性": sex, "齢": age, "斤量": kinryo, "馬体重": weight, "増減": diff,
            "オッズ": odds, "人気": pop, "脚質": style, "地力": base_power, "道悪適性": heavy_apt
        })

    df_out = pd.DataFrame(data)
    if (df_out["人気"] == 0).all():
        df_out["人気"] = df_out["オッズ"].rank(method="min").astype(int)

    meta = {
        "race_id": race_id,
        "race_name": race_name,
        "venue": venue_name if not is_nar else "地方・他",
        "surface": surface,
        "distance": distance,
        "turn_dir": turn_dir,
        "start_time": start_time,
        "race_sub_info": race_sub_info,
        "weather": weather,
        "track_cond": track_cond,
        "is_nar": is_nar,
    }
    return df_out, meta, f"✅ 「{venue_name} / {race_name}」({race_info}) の全{len(data)}頭データを取得しました！"

def fetch_race_result(race_id: str, is_nar: bool = False):
    """
    netkeibaのレース結果ページから、着順・馬番・走破タイム・上がり3F・通過順位を自動取得する
    """
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    base_domain = "nar.netkeiba.com" if is_nar else "race.netkeiba.com"
    url = f"https://{base_domain}/race/result.html?race_id={race_id}"
    soup = fetch_html_soup(url, headers)

    rows = soup.select("table#All_Result_Table tbody tr.HorseList")
    if not rows:
        rows = soup.select("table.RaceTable01 tbody tr")

    results = []
    for row in rows:
        tds = row.select("td")
        if len(tds) < 8:
            continue
        rank_txt = tds[0].get_text(strip=True)
        if not rank_txt.isdigit():
            continue
        rank = int(rank_txt)

        umaban_el = row.select_one("td.Num.Txt_C") or tds[2]
        u_txt = re.sub(r"\D", "", umaban_el.get_text(strip=True))
        if not u_txt:
            continue
        umaban = int(u_txt)

        # 走破タイム
        time_el = row.select_one("td.Time span.RaceTime") or row.select_one("td.Time")
        finish_time = time_el.get_text(strip=True) if time_el else ""

        # 上がり3F
        l3f_el = row.select_one("td.Time.BgBlue02") or row.select_one("td.Time.BgRed02") or row.select_one("td.Time.BgYellow")
        last_3f = None
        if l3f_el and re.match(r"^\d{2}\.\d$", l3f_el.get_text(strip=True)):
            last_3f = float(l3f_el.get_text(strip=True))
        else:
            # クラス名が変わっている場合はtdから 30.0〜49.9 形式を探索
            for td in tds[7:]:
                t = td.get_text(strip=True)
                if re.match(r"^[34]\d\.\d$", t):
                    last_3f = float(t)
                    break

        # コーナー通過順位 (例: 2-2-2-1)
        pass_el = row.select_one("td.PassageRate")
        passing_order = pass_el.get_text(strip=True) if pass_el else ""
        if not passing_order:
            for td in tds:
                t = td.get_text(strip=True)
                if re.match(r"^\d{1,2}(-\d{1,2})+$", t):
                    passing_order = t
                    break

        results.append({
            "rank": rank,
            "馬番": umaban,
            "finish_time": finish_time,
            "last_3f": last_3f,
            "passing_order": passing_order,
        })

    if not results:
        return None, "結果データが取得できませんでした（まだ確定前か、URLが異なる可能性があります）。"
    return pd.DataFrame(results), f"✅ レース結果（全{len(results)}頭分の着順・タイム・上がり3F・通過順位）を取得しました！"

# ==========================================
# 4. コース別自己学習ロジック
# ==========================================
def learn_course_from_result(race_id: str, res_df: pd.DataFrame, learning_rate: float = 0.12):
    if not os.path.exists(HISTORY_FILE):
        return None, "予想履歴ファイルが見つかりません。"

    hist_df = pd.read_csv(HISTORY_FILE, dtype={"race_id": str})
    race_mask = hist_df["race_id"] == str(race_id)
    race_df = hist_df[race_mask].copy()
    if race_df.empty:
        return None, "該当レースの予想履歴が見つかりません。"

    venue = str(race_df["venue"].iloc[0])
    surface = str(race_df["surface"].iloc[0])
    distance = str(int(race_df["distance"].iloc[0]))
    course_key = make_course_key(venue, surface)

    # 履歴CSVに結果（着順・タイム・上がり3F・通過順位）を反映
    for _, r in res_df.iterrows():
        m = race_mask & (hist_df["馬番"] == int(r["馬番"]))
        hist_df.loc[m, "actual_rank"] = int(r["rank"])
        hist_df.loc[m, "finish_time"] = r.get("finish_time", "")
        if pd.notna(r.get("last_3f")):
            hist_df.loc[m, "last_3f"] = float(r["last_3f"])
        hist_df.loc[m, "passing_order"] = r.get("passing_order", "")
    hist_df.to_csv(HISTORY_FILE, index=False, encoding="utf-8-sig")

    # 1〜3着馬を抽出
    top3_df = res_df[res_df["rank"] <= 3]
    top3_umabans = top3_df["馬番"].astype(int).tolist()
    winners = race_df[race_df["馬番"].isin(top3_umabans)]
    if winners.empty:
        return None, "1〜3着の馬番が予想履歴と一致しませんでした。"

    all_data = load_all_learning()
    entry = get_course_learning(venue, surface)
    weights = entry["weights"]

    # ① 5項目の重みをコース別に更新
    for key in weights.keys():
        if key in race_df.columns:
            all_std = race_df[key].std()
            if pd.notna(all_std) and all_std > 1e-6:
                z_diff = (winners[key].mean() - race_df[key].mean()) / all_std
                weights[key] = round(float(np.clip(weights[key] + learning_rate * z_diff, 0.4, 2.0)), 3)

    # ② 好走馬の通過順位から「前残り / 差し傾向 (front_bias)」を学習
    n_horses = max(len(race_df), 1)
    pos_ratios = []
    for p_str in top3_df["passing_order"].dropna():
        nums = [int(x) for x in re.findall(r"\d+", str(p_str))]
        if nums:
            # 4角（最終通過順位）の相対位置 (0.0=先頭, 1.0=最後方)
            pos_ratios.append(nums[-1] / n_horses)
    if pos_ratios:
        avg_pos = float(np.mean(pos_ratios))
        # 平均位置が前寄り(0.35未満)なら正、後ろ寄り(0.55超)なら負へ更新
        race_bias = (0.45 - avg_pos) * 4.0
        entry["front_bias"] = round(float(np.clip(entry["front_bias"] * 0.7 + race_bias * 0.3, -2.5, 2.5)), 2)

    # ③ 好走馬の走破タイム（距離別）＆上がり3Fを蓄積
    valid_secs = [time_str_to_sec(t) for t in top3_df["finish_time"].dropna()]
    valid_secs = [s for s in valid_secs if s is not None]
    if valid_secs:
        race_avg_sec = float(np.mean(valid_secs))
        old_sec = entry["time_records"].get(distance)
        entry["time_records"][distance] = round(race_avg_sec if old_sec is None else (old_sec * 0.7 + race_avg_sec * 0.3), 2)

    valid_l3f = [float(x) for x in top3_df["last_3f"].dropna()]
    if valid_l3f:
        race_l3f = float(np.mean(valid_l3f))
        old_l3f = entry["avg_last3f"]
        entry["avg_last3f"] = round(race_l3f if old_l3f is None else (old_l3f * 0.7 + race_l3f * 0.3), 2)

    entry["weights"] = weights
    entry["learned_races"] = int(entry.get("learned_races", 0)) + 1
    all_data[course_key] = entry
    save_all_learning(all_data)

    return entry, f"🧠 「{venue}・{surface}」の学習データ（通算{entry['learned_races']}レース目）を更新しました！"

# ==========================================
# 5. 展開＆騎手特徴シミュレーションエンジン
# ==========================================
def run_simulation(df, venue, surface, distance, track_cond, weather, track_bias, course_learning, n_sim=10000):
    profile = get_course_profile(venue, surface, distance)
    weights = course_learning["weights"]
    learned_front_bias = float(course_learning.get("front_bias", 0.0))

    df_calc = df.copy()
    n_horses = len(df_calc)
    n_escape = sum(df_calc["脚質"] == "逃げ")
    n_lead = sum(df_calc["脚質"] == "先行")
    front_ratio = (n_escape * 1.8 + n_lead * 1.0) / max(n_horses, 1)

    if n_escape >= 2 or front_ratio >= 0.40 or distance <= 1400:
        pace_type = "ハイ〜ミドルペース（前が流れやすく好位・差し有利）"
        pace_val = 0.8 if n_escape >= 2 else 0.4
        advantage_styles = ["好位", "差し"]
    elif n_escape == 0 and front_ratio <= 0.20:
        pace_type = "スローペース（前残り・逃げ＆先行有利）"
        pace_val = -1.0
        advantage_styles = ["逃げ", "先行"]
    else:
        pace_type = "ミドルペース（好位抜け出し・中団差し有利）"
        pace_val = 0.2
        advantage_styles = ["好位", "先行", "差し"]

    scores, reasons, j_notes = [], [], []
    p_scores, j_scores, w_scores, c_scores, pc_scores = [], [], [], [], []

    for _, row in df_calc.iterrows():
        r_text = []
        waku, weight, diff, style = row["枠"], row["馬体重"], row["増減"], row["脚質"]

        # 0. 地力スコア
        power_s = float(row["地力"])

        # 1. 騎手の戦績＆レース運び評価
        j_info = get_jockey_info(row["騎手"])
        j_s = j_info["rank"]
        j_tags = j_info["tags"]
        j_notes.append(j_info["desc"])

        if style in j_info["styles"]:
            j_s += 1.2
            r_text.append(f"{row['騎手']}({style}◎)")
        if venue in j_info["venues"]:
            j_s += 0.8
        if "dirt_master" in j_tags and surface == "ダート":
            j_s += 1.0
            r_text.append("ダート巧者騎手")
        if "inner_magic" in j_tags and waku <= 3:
            j_s += 1.5
            r_text.append("内枠イン突き◎")
        if "heavy_power" in j_tags and (track_cond in ["重", "不良"] or weather in ["雨", "小雨"]):
            j_s += 1.5
            r_text.append("道悪剛腕騎手")
        if "pace_master" in j_tags and style == "逃げ":
            j_s += 1.5
            r_text.append("逃げペース配分◎")

        # 2. 枠順バイアス評価
        if profile["turf_start"]:
            w_s = (waku - 4.5) * profile["outer_adv"] * 0.6
            if waku >= 7:
                r_text.append("芝スタート外枠恩恵◎")
            elif waku <= 2:
                r_text.append("内枠包まれ注意")
        else:
            w_s = (waku - 4.5) * 0.3 * profile["outer_adv"] - (waku - 4.5) * 0.3 * profile["inner_adv"]
            if profile["inner_adv"] >= 0.8 and waku <= 3:
                r_text.append("小回り内枠ロスなし◎")

        if track_bias == "外伸び（内荒れ）" and waku >= 6:
            w_s += 2.0
            r_text.append("馬場の良い外枠")
        elif track_bias == "内伸び（イン有利）" and waku <= 3:
            w_s += 2.0
            r_text.append("イン有利バイアス◎")

        # 3. 馬場 × 馬体重 × 斤量比
        c_s = 0.0
        if track_cond in ["稍重", "重", "不良"] or weather in ["雨", "小雨"]:
            if surface == "芝":
                c_s += (weight - 470) * 0.05 + (row["道悪適性"] - 3) * 2.5
                if weight >= 495 and row["道悪適性"] >= 4:
                    r_text.append(f"道悪パワー◎({weight}kg)")
            elif style in ["逃げ", "先行", "好位"]:
                c_s += 1.5
                r_text.append("湿った高速ダート前有利")
        elif surface == "ダート" and weight >= 500:
            c_s += 1.2
            r_text.append(f"良ダート大型馬({weight}kg)")

        if diff <= -10:
            c_s -= 2.5
            r_text.append(f"大幅馬体減({diff}kg)")
        elif diff >= 12:
            c_s -= 1.2
            r_text.append(f"大幅馬体増(+{diff}kg)")

        c_s += (0.1166 - (row["斤量"] / max(weight, 400))) * 220
        if row["斤量"] <= 54.0:
            r_text.append(f"軽斤量({row['斤量']}kg)")

        # 4. ペース × 脚質 ＋ コース別学習済み通過順位バイアス
        pc_s = 0.0
        if pace_val >= 0.5:
            if style == "逃げ":
                pc_s -= 2.5
                r_text.append("同型多く苦戦")
            elif style == "好位":
                pc_s += 2.5
                r_text.append("先行直後で展開絶好")
            elif style == "差し":
                pc_s += 2.5
                r_text.append("ペース流れて差し届く")
            elif style == "追込":
                pc_s += 1.0
        elif pace_val < -0.5:
            if style == "逃げ":
                pc_s += 3.5
                r_text.append("スロー逃げ残り濃厚")
            elif style == "先行":
                pc_s += 2.5
                r_text.append("スロー先行有利")
            elif style == "好位":
                pc_s += 1.5
            elif style == "差し":
                pc_s -= 1.5
            elif style == "追込":
                pc_s -= 3.0
        else:
            if style == "好位":
                pc_s += 2.5
                r_text.append("好位抜け出し絶好")
            elif style == "先行":
                pc_s += 1.8
            elif style == "差し":
                pc_s += 1.5

        # コース別の学習済み脚質傾向を加算
        if abs(learned_front_bias) >= 0.2:
            if style in ["逃げ", "先行"]:
                pc_s += learned_front_bias
                if learned_front_bias > 0.5:
                    r_text.append("学習:前残りコース◎")
            elif style in ["差し", "追込"]:
                pc_s -= learned_front_bias
                if learned_front_bias < -0.5:
                    r_text.append("学習:差し決まるコース◎")

        total_score = (
            power_s * weights["power_score"]
            + j_s * weights["jockey_score"]
            + w_s * weights["waku_score"]
            + c_s * weights["cond_score"]
            + pc_s * weights["pace_score"]
        )

        p_scores.append(round(power_s, 2))
        j_scores.append(round(j_s, 2))
        w_scores.append(round(w_s, 2))
        c_scores.append(round(c_s, 2))
        pc_scores.append(round(pc_s, 2))
        scores.append(total_score)
        reasons.append(" / ".join(r_text) if r_text else "標準的な条件")

    df_calc["power_score"] = p_scores
    df_calc["jockey_score"] = j_scores
    df_calc["waku_score"] = w_scores
    df_calc["cond_score"] = c_scores
    df_calc["pace_score"] = pc_scores
    df_calc["騎手特徴"] = j_notes
    df_calc["総合展開指数"] = np.round(scores, 1)
    df_calc["展開評価コメント"] = reasons

    # モンテカルロ・シミュレーション（10,000回試行）
    sim_matrix = np.zeros((n_sim, n_horses))
    for i, (_, row) in enumerate(df_calc.iterrows()):
        j_info = get_jockey_info(row["騎手"])
        std_dev = 4.2 if row["脚質"] in ["差し", "追込"] else 3.5
        if "wild" in j_info["tags"]:
            std_dev += 1.5
        sim_matrix[:, i] = np.random.normal(loc=row["総合展開指数"], scale=std_dev, size=n_sim)

    ranks = np.argsort(-sim_matrix, axis=1)
    win_counts, top3_counts = np.zeros(n_horses), np.zeros(n_horses)
    for i in range(n_horses):
        win_counts[i] = np.sum(ranks[:, 0] == i)
        top3_counts[i] = np.sum(np.any(ranks[:, :3] == i, axis=1))

    df_calc["勝率(%)"] = np.round(win_counts / n_sim * 100, 1)
    df_calc["複勝率(%)"] = np.round(top3_counts / n_sim * 100, 1)
    df_calc["単勝期待値(%)"] = np.round((df_calc["勝率(%)"] / 100.0) * df_calc["オッズ"] * 100, 1)
    df_calc["妙味スコア"] = np.round(df_calc["複勝率(%)"] * np.sqrt(df_calc["オッズ"]) / 10, 1)

    df_calc = df_calc.sort_values(by="総合展開指数", ascending=False).reset_index(drop=True)
    marks = ["◎", "◯", "▲", "☆", "△", "△", "△"] + ["無"] * max(0, n_horses - 7)
    df_calc.insert(0, "印", marks[:n_horses])

    flow_info = {
        "pace_type": pace_type,
        "advantage_styles": advantage_styles,
        "n_escape": n_escape,
        "n_lead": n_lead,
        "fav_frame": "外枠有利" if (profile["outer_adv"] > 0.5 or track_bias == "外伸び（内荒れ）") else ("内枠有利" if (profile["inner_adv"] > 0.5 or track_bias == "内伸び（イン有利）") else "フラット"),
    }
    return df_calc, flow_info, profile

# ==========================================
# 6. アプリ画面（UI：3タブ構成）
# ==========================================
st.title("🏇 全競馬場対応・コース別自己学習＆展開予想AI")

if "current_df" not in st.session_state:
    st.session_state["current_df"] = pd.DataFrame([
        {"枠": 2, "馬番": 3, "馬名": "コスモツクヨミ", "騎手": "横山武", "性": "牡", "齢": 4, "斤量": 56.0, "馬体重": 486, "増減": -4, "オッズ": 3.0, "人気": 2, "脚質": "先行", "地力": 84, "道悪適性": 3},
        {"枠": 4, "馬番": 7, "馬名": "オーケーエース", "騎手": "石橋脩", "性": "牡", "齢": 4, "斤量": 56.0, "馬体重": 466, "増減": 2, "オッズ": 1.9, "人気": 1, "脚質": "好位", "地力": 87, "道悪適性": 3},
        {"枠": 4, "馬番": 8, "馬名": "キュータンチャン", "騎手": "佐々木", "性": "牝", "齢": 4, "斤量": 56.0, "馬体重": 530, "増減": 10, "オッズ": 21.4, "人気": 4, "脚質": "先行", "地力": 76, "道悪適性": 4},
        {"枠": 5, "馬番": 9, "馬名": "コールレスポンス", "騎手": "野中", "性": "牡", "齢": 4, "斤量": 56.0, "馬体重": 506, "増減": 2, "オッズ": 19.2, "人気": 3, "脚質": "差し", "地力": 77, "道悪適性": 4},
    ])
    st.session_state["race_id"] = "202605050401"
    st.session_state["race_name"] = "サンプルレース"
    st.session_state["venue"] = "東京"
    st.session_state["surface"] = "ダート"
    st.session_state["distance"] = 1400
    st.session_state["weather"] = "曇"
    st.session_state["track_cond"] = "良"
    st.session_state["start_time"] = "不明"
    st.session_state["turn_dir"] = "左"
    st.session_state["race_sub_info"] = ""
    st.session_state["is_nar"] = False

with st.sidebar:
    st.header("⚙️ レース条件（URLから自動設定）")
    venues = ["札幌", "函館", "福島", "新潟", "東京", "中山", "中京", "京都", "阪神", "小倉", "地方・他"]
    venue = st.selectbox("開催競馬場", venues, index=venues.index(st.session_state["venue"]) if st.session_state["venue"] in venues else 4)
    surface = st.selectbox("芝 / ダート", ["芝", "ダート"], index=0 if st.session_state["surface"] == "芝" else 1)
    distance = st.number_input("距離 (m)", min_value=800, max_value=3600, value=int(st.session_state["distance"]), step=100)
    w_list = ["晴", "曇", "小雨", "雨"]
    weather = st.selectbox("天候", w_list, index=w_list.index(st.session_state["weather"]) if st.session_state["weather"] in w_list else 0)
    tc_list = ["良", "稍重", "重", "不良"]
    track_cond = st.selectbox("馬場状態", tc_list, index=tc_list.index(st.session_state["track_cond"]) if st.session_state["track_cond"] in tc_list else 0)
    track_bias = st.radio("当日の馬場バイアス", ["フラット", "外伸び（内荒れ）", "内伸び（イン有利）"], index=0)
    st.info(f"**【{venue}{surface}{distance}mの特徴】**\n{get_course_profile(venue, surface, distance)['desc']}")

tab1, tab2, tab3 = st.tabs(["🔮 レース予想（モンテカルロ＆展開）", "📝 結果自動取得＆コース別学習", "📊 コース別学習データ＆履歴"])

# ==========================================
# タブ1：レース予想
# ==========================================
with tab1:
    st.subheader("🌐 1. レースデータの自動取得（詳細・オッズ・騎手・脚質すべて自動）")
    col_u1, col_u2 = st.columns([3, 1])
    with col_u1:
        race_input = st.text_input("netkeibaの「出馬表URL」または「12桁のレースID」を貼り付け", value="https://race.netkeiba.com/race/shutuba.html?race_id=202605050401")
    with col_u2:
        st.write("")
        st.write("")
        if st.button("📥 データ全自動取得", use_container_width=True):
            with st.spinner("出馬表・詳細条件・オッズ・騎手・過去走の脚質を解析中..."):
                fetched_df, meta, msg = fetch_race_data(race_input)
                if fetched_df is not None and not fetched_df.empty:
                    st.session_state["current_df"] = fetched_df
                    for k, v in meta.items():
                        st.session_state[k] = v
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    # 適用中のコース別学習ステータスを表示
    active_learning = get_course_learning(venue, surface)
    learned_n = active_learning["learned_races"]
    bias_txt = "前残り傾向" if active_learning["front_bias"] > 0.3 else ("差し傾向" if active_learning["front_bias"] < -0.3 else "フラット")
    ref_time_sec = active_learning["time_records"].get(str(int(distance)))
    ref_time_str = sec_to_time_str(ref_time_sec) if ref_time_sec else "未計測"
    ref_l3f = f"{active_learning['avg_last3f']}秒" if active_learning["avg_last3f"] else "未計測"

    st.caption(
        f"**{st.session_state['race_name']}** ｜ 発走: {st.session_state['start_time']} ｜ 回り: {st.session_state['turn_dir']} ｜ {st.session_state['race_sub_info']}\n\n"
        f"🧠 **適用中のコース学習（{venue}・{surface}）**: 学習済み {learned_n}レース ｜ 脚質傾向: {bias_txt} ({active_learning['front_bias']:+.2f}) ｜ "
        f"{distance}m好走基準タイム: {ref_time_str} ｜ 平均上がり3F: {ref_l3f}"
    )

    st.subheader("📋 2. 自動取得された出馬表データ（オッズ・脚質の微調整も可能）")
    edited_df = st.data_editor(
        st.session_state["current_df"],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "脚質": st.column_config.SelectboxColumn("脚質", options=["逃げ", "先行", "好位", "差し", "追込"], required=True),
            "性": st.column_config.SelectboxColumn("性", options=["牡", "牝", "セ"], required=True),
        }
    )

    if st.button("🚀 モンテカルロ法 ＆ 展開予想を実行（10,000回試行）", type="primary", use_container_width=True):
        if len(edited_df) >= 3:
            result_df, flow_info, profile = run_simulation(
                edited_df, venue, surface, distance, track_cond, weather, track_bias, active_learning
            )
            save_meta = {
                "race_id": st.session_state["race_id"],
                "race_name": st.session_state["race_name"],
                "venue": venue,
                "surface": surface,
                "distance": distance,
                "is_nar": st.session_state.get("is_nar", False),
            }
            save_prediction_log(save_meta, result_df)

            st.divider()

            # 予想①：モンテカルロ法
            st.subheader("🎲 予想①：モンテカルロ法（10,000回シミュレーション統計）")
            mc_cols = ["印", "枠", "馬番", "馬名", "人気", "オッズ", "勝率(%)", "複勝率(%)", "単勝期待値(%)", "妙味スコア"]
            st.dataframe(
                result_df[mc_cols].sort_values(by="勝率(%)", ascending=False),
                use_container_width=True,
                hide_index=True
            )

            value_horses = result_df[result_df["単勝期待値(%)"] >= 100.0].sort_values(by="単勝期待値(%)", ascending=False)
            if not value_horses.empty:
                st.success(
                    "🔥 **期待値100%超えのお宝馬（勝率×オッズ）**： "
                    + " ／ ".join([f"{int(r['馬番'])}番 {r['馬名']}（単勝{r['オッズ']}倍・期待値{r['単勝期待値(%)']}%）" for _, r in value_horses.iterrows()])
                )

            st.divider()

            # 予想②：展開予想
            st.subheader(f"🌪️ 予想②：展開＆騎手特徴予想（{venue}{surface}{distance}m・{weather}/{track_cond}）")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("逃げ / 先行頭数", f"{flow_info['n_escape']}頭 / {flow_info['n_lead']}頭")
            m2.metric("有利な脚質", "・".join(flow_info["advantage_styles"]))
            m3.metric("枠順傾向", flow_info["fav_frame"])
            m4.metric("直線形状", profile["slope"])

            st.info(f"**想定ペース**：{flow_info['pace_type']}")

            flow_cols = ["印", "枠", "馬番", "馬名", "騎手", "騎手特徴", "脚質", "総合展開指数", "展開評価コメント"]
            st.dataframe(result_df[flow_cols], use_container_width=True, hide_index=True)

            # 推奨買い目
            h, t, a = result_df.iloc[0], result_df.iloc[1], result_df.iloc[2]
            st.subheader("🎫 推奨買い目（ワイド ＆ 三連複フォーメーション）")
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                st.markdown("#### 🎯 ワイド推奨")
                st.write(f"**軸馬：◎ {h['馬番']}番 {h['馬名']}（{h['騎手']}）**｜複勝率 {h['複勝率(%)']}%")
                st.write(f"・本線：**{h['馬番']} － {t['馬番']}** （{t['馬名']} / {t['騎手']}）")
                st.write(f"・本線：**{h['馬番']} － {a['馬番']}** （{a['馬名']} / {a['騎手']}）")
                if len(result_df) >= 4:
                    renka = result_df.iloc[3:min(8, len(result_df))]
                    hole = renka.sort_values(by="妙味スコア", ascending=False).iloc[0]
                    st.write(f"・妙味穴：**{h['馬番']} － {hole['馬番']}** （{hole['馬名']} / {hole['騎手']}：単勝{hole['オッズ']}倍）")
            with col_b2:
                st.markdown("#### 🔥 三連複フォーメーション")
                r_nums = [str(r['馬番']) for _, r in result_df.iloc[1:min(7, len(result_df))].iterrows()]
                sec_nums = [str(r['馬番']) for _, r in result_df.iloc[1:min(4, len(result_df))].iterrows()]
                st.write(f"・**1列目（軸）**：**{h['馬番']}**")
                st.write(f"・**2列目（相手本線）**：**{', '.join(sec_nums)}**")
                st.write(f"・**3列目（ヒモ）**：**{', '.join(r_nums)}**")

# ==========================================
# タブ2：結果自動取得＆コース別学習
# ==========================================
with tab2:
    st.subheader("📝 レース結果を自動取得してコース別に学習させる")
    st.write("netkeibaの結果ページから **着順・走破タイム・上がり3F・通過順位** を自動で取得し、開催場所・芝ダートごとの傾向を学習します。")

    if os.path.exists(HISTORY_FILE):
        hist_df = pd.read_csv(HISTORY_FILE, dtype={"race_id": str})
        races = hist_df[["race_id", "race_name", "venue", "surface", "distance", "is_nar"]].drop_duplicates().iloc[::-1]
        race_options = {
            f"{row['venue']}{row['surface']}{row['distance']}m | {row['race_name']} (ID: {row['race_id']})": row
            for _, row in races.iterrows()
        }

        selected_label = st.selectbox("結果を取得するレースを選択", list(race_options.keys()))
        sel_row = race_options[selected_label]
        sel_race_id = str(sel_row["race_id"])
        sel_is_nar = bool(sel_row["is_nar"]) if pd.notna(sel_row["is_nar"]) else False

        if st.button("📥 netkeibaから結果を自動取得して学習する", type="primary"):
            with st.spinner("結果ページから着順・タイム・上がり3F・通過順位を取得中..."):
                res_df, msg = fetch_race_result(sel_race_id, is_nar=sel_is_nar)
                if res_df is not None:
                    st.success(msg)
                    st.dataframe(res_df.head(5), use_container_width=True, hide_index=True)
                    updated_entry, learn_msg = learn_course_from_result(sel_race_id, res_df)
                    if updated_entry:
                        st.success(learn_msg)
                        st.json({WEIGHT_LABELS[k]: v for k, v in updated_entry["weights"].items()})
                    else:
                        st.error(learn_msg)
                else:
                    st.error(msg)

        # 手動入力の保険（結果ページが取れないとき用）
        with st.expander("🛠️ うまく取得できない場合：手動で1〜3着を入力して学習"):
            c1, c2, c3 = st.columns(3)
            r1 = c1.number_input("1着の馬番", 1, 18, 1)
            r2 = c2.number_input("2着の馬番", 1, 18, 2)
            r3 = c3.number_input("3着の馬番", 1, 18, 3)
            if st.button("手動結果で学習する"):
                manual_df = pd.DataFrame([
                    {"rank": 1, "馬番": r1, "finish_time": "", "last_3f": np.nan, "passing_order": ""},
                    {"rank": 2, "馬番": r2, "finish_time": "", "last_3f": np.nan, "passing_order": ""},
                    {"rank": 3, "馬番": r3, "finish_time": "", "last_3f": np.nan, "passing_order": ""},
                ])
                updated_entry, learn_msg = learn_course_from_result(sel_race_id, manual_df)
                if updated_entry:
                    st.success(learn_msg)
                else:
                    st.error(learn_msg)
    else:
        st.info("まだ予想履歴がありません。まずは「🔮 レース予想」タブで予想を実行してください。")

# ==========================================
# タブ3：コース別学習データ＆履歴の確認
# ==========================================
with tab3:
    st.subheader("📊 コース別の学習済みデータ（重み・脚質傾向・基準タイム）")
    all_learning = load_all_learning()

    if all_learning:
        selected_course = st.selectbox("確認するコースを選択", list(all_learning.keys()))
        c_data = all_learning[selected_course]

        k1, k2, k3 = st.columns(3)
        k1.metric("学習レース数", f"{c_data.get('learned_races', 0)} レース")
        fb = c_data.get("front_bias", 0.0)
        k2.metric("学習済み脚質バイアス", f"{fb:+.2f}", "前残り寄り" if fb > 0 else "差し寄り")
        k3.metric("好走馬の平均上がり3F", f"{c_data.get('avg_last3f')}秒" if c_data.get("avg_last3f") else "未計測")

        st.markdown("#### 要素別の重み倍率")
        w_series = pd.Series({WEIGHT_LABELS[k]: v for k, v in c_data["weights"].items()})
        st.bar_chart(w_series)

        if c_data.get("time_records"):
            st.markdown("#### 距離別の好走基準タイム（1〜3着平均）")
            t_rows = [{"距離": f"{d}m", "基準タイム": sec_to_time_str(s)} for d, s in sorted(c_data["time_records"].items())]
            st.table(pd.DataFrame(t_rows))

        if st.button(f"🗑️ 「{selected_course}」の学習データをリセット"):
            del all_learning[selected_course]
            save_all_learning(all_learning)
            st.success(f"{selected_course} の学習データをリセットしました。")
            st.rerun()
    else:
        st.info("まだコース別の学習データがありません。レース後に「📝 結果自動取得＆コース別学習」タブから結果を取り込むと蓄積されます。")

    if os.path.exists(HISTORY_FILE):
        st.subheader("📜 過去の予想・結果ログ（タイム・通過順位込み）")
        st.dataframe(pd.read_csv(HISTORY_FILE, dtype={"race_id": str}), use_container_width=True, hide_index=True)
