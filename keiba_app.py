import streamlit as st
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import re

st.set_page_config(page_title="全競馬場対応・騎手＆展開予想AI", layout="wide")

# ==========================================
# 1. 騎手の戦績ランク＆レース運び特徴データベース
# ==========================================
# rank: 戦績評価点, styles: 得意な脚質, venues: 得意な競馬場,
# tags: 特殊スキル (inner_magic=イン突き, heavy_power=道悪剛腕, dirt_master=ダート巧者, pace_master=逃げペース配分, wild=一発大穴型)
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

    return {"venue": venue, "surface": surface, "distance": distance, "turf_start": turf_start, "outer_adv": outer_adv, "inner_adv": inner_adv, "slope": slope, "desc": desc}

# ==========================================
# 3. スクレイピング関数（騎手データ取得を追加）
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
    venue_name = VENUE_MAP.get(race_id[4:6], "東京")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    is_nar = "nar.netkeiba.com" in url_or_id
    base_domain = "nar.netkeiba.com" if is_nar else "race.netkeiba.com"

    soup = fetch_html_soup(f"https://{base_domain}/race/shutuba.html?race_id={race_id}", headers)
    soup_past = fetch_html_soup(f"https://{base_domain}/race/shutuba_past.html?race_id={race_id}", headers)

    title_el = soup.select_one(".RaceName")
    race_name = title_el.get_text(strip=True) if title_el else f"レースID: {race_id}"
    data01_el = soup.select_one(".RaceData01")
    race_info = data01_el.get_text(strip=True) if data01_el else ""

    surface = "ダート" if "ダ" in race_info else "芝"
    dist_m = re.search(r'(\d{4})m', race_info)
    distance = int(dist_m.group(1)) if dist_m else 1600

    weather = next((w for w in ["小雨", "雨", "曇", "晴"] if w in race_info), "晴")
    track_cond = next((tc for tc in ["不良", "稍重", "重", "良"] if tc in race_info), "良")

    style_map, rank_map = {}, {}
    for p_row in soup_past.select("tr.HorseList"):
        u_el = p_row.select_one("td[class^='Umaban']")
        if not u_el: continue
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
            if min_p == 1 or avg_p <= 2.2: style_map[u_num] = "逃げ"
            elif avg_p <= 4.5: style_map[u_num] = "先行"
            elif avg_p <= 8.0: style_map[u_num] = "好位"
            elif avg_p <= 12.0: style_map[u_num] = "差し"
            else: style_map[u_num] = "追込"
        if ranks:
            rank_map[u_num] = sum(ranks) / len(ranks)

    odds_map = {}
    try:
        odds_json = requests.get(f"https://{base_domain}/api/api_get_jra_odds.html?race_id={race_id}&type=1", headers=headers, timeout=4).json()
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
        waku_el, umaban_el = row.select_one("td[class^='Waku']"), row.select_one("td[class^='Umaban']")
        if not waku_el or not umaban_el: continue
        u_str = re.sub(r'\D', '', umaban_el.get_text())
        if not u_str: continue
        waku = int(re.sub(r'\D', '', waku_el.get_text()) or 1)
        umaban = int(u_str)

        name_el = row.select_one(".HorseName a") or row.select_one(".HorseInfo a")
        name = name_el.get_text(strip=True) if name_el else f"馬{umaban}"

        # 騎手名の取得
        jockey_el = row.select_one("td.Jockey a") or row.select_one("td.Jockey")
        jockey = jockey_el.get_text(strip=True) if jockey_el else "不明"

        barei_el = row.select_one("td.Barei")
        sex_m = re.search(r'(牡|牝|セ)', barei_el.get_text(strip=True) if barei_el else row.get_text())
        sex = sex_m.group(1) if sex_m else "牡"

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
                if om: odds = float(om.group(0))
        if odds <= 1.0: odds = 20.0

        style = style_map.get(umaban, "好位" if odds <= 15.0 else "差し")
        base_power = int(np.clip(90 - np.log10(max(odds, 1.1)) * 12, 66, 90))
        if umaban in rank_map:
            if rank_map[umaban] <= 2.5: base_power = min(92, base_power + 3)
            elif rank_map[umaban] >= 9.0: base_power = max(65, base_power - 2)

        heavy_apt = 4 if weight >= 496 else (2 if weight <= 436 else 3)

        data.append({
            "枠": waku, "馬番": umaban, "馬名": name, "騎手": jockey, "性": sex,
            "斤量": kinryo, "馬体重": weight, "増減": diff,
            "オッズ": odds, "脚質": style, "地力": base_power, "道悪適性": heavy_apt
        })

    meta = {"race_name": race_name, "venue": venue_name if not is_nar else "地方・他", "surface": surface, "distance": distance, "weather": weather, "track_cond": track_cond}
    return pd.DataFrame(data), meta, f"✅ 「{venue_name} / {race_name}」({race_info}) の全{len(data)}頭・騎手データを取得しました！"

# ==========================================
# 4. 展開＆騎手特徴シミュレーションエンジン
# ==========================================
def run_simulation(df, venue, surface, distance, track_cond, weather, track_bias, n_sim=10000):
    profile = get_course_profile(venue, surface, distance)
    df_calc = df.copy()
    n_horses = len(df_calc)
    n_escape = sum(df_calc["脚質"] == "逃げ")
    n_lead = sum(df_calc["脚質"] == "先行")
    front_ratio = (n_escape * 1.8 + n_lead * 1.0) / max(n_horses, 1)

    if n_escape >= 2 or front_ratio >= 0.40 or distance <= 1400:
        pace_type, pace_val = "ハイ〜ミドルペース（前が流れやすく好位・差し有利）", (0.8 if n_escape >= 2 else 0.4)
    elif n_escape == 0 and front_ratio <= 0.20:
        pace_type, pace_val = "スローペース（前残り・逃げ＆先行有利）", -1.0
    else:
        pace_type, pace_val = "ミドルペース（好位抜け出し・中団差し有利）", 0.2

    scores, reasons, j_notes = [], [], []
    for idx, row in df_calc.iterrows():
        score = float(row["地力"])
        r_text = []
        waku, weight, diff, style = row["枠"], row["馬体重"], row["増減"], row["脚質"]

        # --- ① 騎手の戦績＆レース運び評価 ---
        j_info = get_jockey_info(row["騎手"])
        j_score = j_info["rank"]
        j_tags = j_info["tags"]
        j_notes.append(j_info["desc"])

        # 馬の脚質 × 騎手の得意なレース運びが一致
        if style in j_info["styles"]:
            j_score += 1.2
            r_text.append(f"{row['騎手']}({style}◎)")
        # 得意な競馬場
        if venue in j_info["venues"]:
            j_score += 0.8
        # 特殊スキル発動
        if "dirt_master" in j_tags and surface == "ダート":
            j_score += 1.0
            r_text.append("ダート巧者騎手")
        if "inner_magic" in j_tags and waku <= 3:
            j_score += 1.5
            r_text.append("内枠イン突き◎")
        if "heavy_power" in j_tags and (track_cond in ["重", "不良"] or weather in ["雨", "小雨"]):
            j_score += 1.5
            r_text.append("道悪剛腕騎手")
        if "pace_master" in j_tags and style == "逃げ":
            j_score += 1.5
            r_text.append("逃げペース配分◎")
        score += j_score

        # --- ② 枠順バイアス ---
        if profile["turf_start"]:
            waku_bonus = (waku - 4.5) * profile["outer_adv"] * 0.6
            if waku >= 7: r_text.append("芝スタート外枠恩恵◎")
            elif waku <= 2: r_text.append("内枠包まれ注意")
        else:
            waku_bonus = (waku - 4.5) * 0.3 * profile["outer_adv"] - (waku - 4.5) * 0.3 * profile["inner_adv"]
            if profile["inner_adv"] >= 0.8 and waku <= 3: r_text.append("小回り内枠ロスなし◎")

        if track_bias == "外伸び（内荒れ）" and waku >= 6: waku_bonus += 2.0; r_text.append("馬場の良い外枠")
        elif track_bias == "内伸び（イン有利）" and waku <= 3: waku_bonus += 2.0; r_text.append("イン有利バイアス◎")
        score += waku_bonus

        # --- ③ 馬場 × 馬体重 × 斤量比 ---
        if track_cond in ["稍重", "重", "不良"] or weather in ["雨", "小雨"]:
            if surface == "芝":
                score += (weight - 470) * 0.05 + (row["道悪適性"] - 3) * 2.5
                if weight >= 495 and row["道悪適性"] >= 4: r_text.append(f"道悪パワー◎({weight}kg)")
            elif style in ["逃げ", "先行", "好位"]:
                score += 1.5; r_text.append("湿った高速ダート前有利")
        elif surface == "ダート" and weight >= 500:
            score += 1.2; r_text.append(f"良ダート大型馬({weight}kg)")

        if diff <= -10: score -= 2.5; r_text.append(f"大幅馬体減({diff}kg)")
        elif diff >= 12: score -= 1.2; r_text.append(f"大幅馬体増(+{diff}kg)")

        score += (0.1166 - (row["斤量"] / max(weight, 400))) * 220
        if row["斤量"] <= 54.0: r_text.append(f"軽斤量({row['斤量']}kg)")

        # --- ④ ペース × 脚質 ---
        if pace_val >= 0.5:
            if style == "逃げ": score -= 2.5; r_text.append("同型多く苦戦")
            elif style == "好位": score += 2.5; r_text.append("先行直後で展開絶好")
            elif style == "差し": score += 2.5; r_text.append("ペース流れて差し届く")
            elif style == "追込": score += 1.0
        elif pace_val < -0.5:
            if style == "逃げ": score += 3.5; r_text.append("スロー逃げ残り濃厚")
            elif style == "先行": score += 2.5; r_text.append("スロー先行有利")
            elif style == "好位": score += 1.5
            elif style == "差し": score -= 1.5
            elif style == "追込": score -= 3.0
        else:
            if style == "好位": score += 2.5; r_text.append("好位抜け出し絶好")
            elif style == "先行": score += 1.8
            elif style == "差し": score += 1.5

        scores.append(score)
        reasons.append(" / ".join(r_text) if r_text else "標準的な条件")

    df_calc["騎手特徴"] = j_notes
    df_calc["総合展開指数"] = np.round(scores, 1)
    df_calc["展開評価コメント"] = reasons

    # モンテカルロ・シミュレーション（一発型騎手はブレ幅を大きく設定）
    sim_matrix = np.zeros((n_sim, n_horses))
    for i, (_, row) in enumerate(df_calc.iterrows()):
        j_info = get_jockey_info(row["騎手"])
        std_dev = 4.2 if row["脚質"] in ["差し", "追込"] else 3.5
        if "wild" in j_info["tags"]:
            std_dev += 1.5
        sim_matrix[:, i] = np.random.normal(loc=row["総合展開指数"], scale=std_dev, size=n_sim)

    ranks = np.argsort(-sim_matrix, axis=1)
    win_counts, top3_counts = np.zeros(n_horses), np.zeros(n_horses)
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
# 5. アプリ画面（UI）
# ==========================================
st.title("🏇 全競馬場対応・騎手特徴＆展開予想AI")

if "current_df" not in st.session_state:
    st.session_state["current_df"] = pd.DataFrame([
        {"枠": 2, "馬番": 3, "馬名": "コスモツクヨミ", "騎手": "横山武", "性": "牡", "斤量": 56.0, "馬体重": 486, "増減": -4, "オッズ": 3.0, "脚質": "先行", "地力": 84, "道悪適性": 3},
        {"枠": 4, "馬番": 7, "馬名": "オーケーエース", "騎手": "石橋脩", "性": "牡", "斤量": 56.0, "馬体重": 466, "増減": 2, "オッズ": 1.9, "脚質": "好位", "地力": 87, "道悪適性": 3},
        {"枠": 4, "馬番": 8, "馬名": "キュータンチャン", "騎手": "佐々木", "性": "牝", "斤量": 56.0, "馬体重": 530, "増減": 10, "オッズ": 21.4, "脚質": "先行", "地力": 76, "道悪適性": 4},
        {"枠": 5, "馬番": 9, "馬名": "コールレスポンス", "騎手": "野中", "性": "牡", "斤量": 56.0, "馬体重": 506, "増減": 2, "オッズ": 19.2, "脚質": "差し", "地力": 77, "道悪適性": 4},
    ])
    st.session_state["venue"] = "東京"
    st.session_state["surface"] = "ダート"
    st.session_state["distance"] = 1400
    st.session_state["weather"] = "曇"
    st.session_state["track_cond"] = "良"

st.subheader("🌐 1. レースデータの自動取得（騎手・馬体重・脚質すべて自動）")
col_u1, col_u2 = st.columns([3, 1])
with col_u1:
    race_input = st.text_input("netkeibaの「出馬表URL」または「12桁のレースID」を貼り付け", value="https://race.netkeiba.com/race/shutuba.html?race_id=202605050401")
with col_u2:
    st.write("")
    st.write("")
    if st.button("📥 データ全自動取得", use_container_width=True):
        with st.spinner("出馬表・騎手・馬体重・過去走の脚質を解析中..."):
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
    venue = st.selectbox("開催競馬場", venues, index=venues.index(st.session_state["venue"]) if st.session_state["venue"] in venues else 4)
    surface = st.selectbox("芝 / ダート", ["芝", "ダート"], index=0 if st.session_state["surface"] == "芝" else 1)
    distance = st.number_input("距離 (m)", min_value=800, max_value=3600, value=int(st.session_state["distance"]), step=100)
    w_list = ["晴", "曇", "小雨", "雨"]
    weather = st.selectbox("天候", w_list, index=w_list.index(st.session_state["weather"]) if st.session_state["weather"] in w_list else 0)
    tc_list = ["良", "稍重", "重", "不良"]
    track_cond = st.selectbox("馬場状態", tc_list, index=tc_list.index(st.session_state["track_cond"]) if st.session_state["track_cond"] in tc_list else 0)
    track_bias = st.radio("当日の馬場バイアス", ["フラット", "外伸び（内荒れ）", "内伸び（イン有利）"], index=0)
    st.info(f"**【{venue}{surface}{distance}mの特徴】**\n{get_course_profile(venue, surface, distance)['desc']}")

st.subheader("📋 2. 自動取得された出馬表データ（騎手・脚質の微調整も可能）")
edited_df = st.data_editor(
    st.session_state["current_df"],
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "脚質": st.column_config.SelectboxColumn("脚質", options=["逃げ", "先行", "好位", "差し", "追込"], required=True),
        "性": st.column_config.SelectboxColumn("性", options=["牡", "牝", "セ"], required=True),
    }
)

if st.button("🚀 騎手特徴×展開シミュレーション＆買い目算出（10,000回試行）", type="primary", use_container_width=True):
    if len(edited_df) >= 3:
        result_df, pace_type, profile = run_simulation(edited_df, venue, surface, distance, track_cond, weather, track_bias)
        st.divider()
        st.subheader(f"📊 AI展開予想：{venue}{surface}{distance}m（{weather}・{track_cond}）")
        st.markdown(f"**予想ペース：{pace_type}** ｜ 直線形状：{profile['slope']}")
        show_cols = ["印", "枠", "馬番", "馬名", "騎手", "騎手特徴", "脚質", "オッズ", "総合展開指数", "勝率(%)", "複勝率(%)", "妙味スコア", "展開評価コメント"]
        st.dataframe(result_df[show_cols], use_container_width=True, hide_index=True)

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
