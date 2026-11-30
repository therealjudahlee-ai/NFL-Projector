from datetime import datetime
import itertools
import os
import re
import subprocess
import sys
from nba_api.stats.endpoints import leaguegamelog
import nflreadpy as nfl
import numpy as np
import pandas as pd
import requests
from scipy.optimize import Bounds, LinearConstraint, milp

N_SIMS = 1_000_000

NFL_STADIUMS = {
    "ARI": (33.5276, -112.2626, "retractable"),
    "ATL": (33.7554, -84.4008, "retractable"),
    "BAL": (39.2780, -76.6227, "outdoors"),
    "BUF": (42.7738, -78.7870, "outdoors"),
    "CAR": (35.2258, -80.8528, "outdoors"),
    "CHI": (41.8623, -87.6167, "outdoors"),
    "CIN": (39.0955, -84.5161, "outdoors"),
    "CLE": (41.5061, -81.6995, "outdoors"),
    "DAL": (32.7473, -97.0945, "retractable"),
    "DEN": (39.7439, -105.0201, "outdoors"),
    "DET": (42.3400, -83.0456, "dome"),
    "GB": (44.5013, -88.0622, "outdoors"),
    "HOU": (29.6847, -95.4107, "retractable"),
    "IND": (39.7601, -86.1639, "retractable"),
    "JAX": (30.3240, -81.6373, "outdoors"),
    "KC": (39.0489, -94.4839, "outdoors"),
    "LA": (33.9535, -118.3392, "dome"),
    "LAC": (33.9535, -118.3392, "dome"),
    "LV": (36.0909, -115.1833, "dome"),
    "MIA": (25.9580, -80.2389, "outdoors"),
    "MIN": (44.9736, -93.2575, "dome"),
    "NE": (42.0909, -71.2643, "outdoors"),
    "NO": (29.9511, -90.0812, "dome"),
    "NYG": (40.8135, -74.0745, "outdoors"),
    "NYJ": (40.8135, -74.0745, "outdoors"),
    "PHI": (39.9008, -75.1675, "outdoors"),
    "PIT": (40.4468, -80.0158, "outdoors"),
    "SEA": (47.5952, -122.3316, "outdoors"),
    "SF": (37.4033, -121.9694, "outdoors"),
    "TB": (27.9759, -82.5033, "outdoors"),
    "TEN": (36.1665, -86.7713, "outdoors"),
    "WAS": (38.9076, -76.8645, "outdoors"),
}


def _safe_float(val, default=0.0):
    try:
        f = float(val)
        return default if (np.isnan(f) or np.isinf(f)) else f
    except Exception:
        return default


def _norm_name(name):
    s = re.sub(r"[^a-z0-9\s]", "", str(name).lower()).strip()
    for suffix in [" jr", " sr", " ii", " iii", " iv"]:
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    return s


def _ensure_nfl_derived_cols(df):
    df = df.copy()
    if "anytime_td" not in df.columns:
        r_td = df["rushing_tds"].fillna(0) if "rushing_tds" in df.columns else 0
        c_td = df["receiving_tds"].fillna(0) if "receiving_tds" in df.columns else 0
        s_td = df["special_teams_tds"].fillna(0) if "special_teams_tds" in df.columns else 0
        df["anytime_td"] = r_td + c_td + s_td
    if "rush_rec_yards" not in df.columns:
        ru_y = df["rushing_yards"].fillna(0) if "rushing_yards" in df.columns else 0
        re_y = df["receiving_yards"].fillna(0) if "receiving_yards" in df.columns else 0
        df["rush_rec_yards"] = ru_y + re_y
    if "touches" not in df.columns:
        car = df["carries"].fillna(0) if "carries" in df.columns else 0
        tgt = df["targets"].fillna(0) if "targets" in df.columns else 0
        df["touches"] = car + tgt
    return df


def prob_to_american_odds(prob):
    p = float(np.clip(_safe_float(prob, 0.5), 0.01, 0.99))
    if p >= 0.50:
        return f"{int(round(-100.0 * p / (1.0 - p)))}"
    return f"+{int(round(100.0 * (1.0 - p) / p))}"


def american_to_decimal(odds_val):
    try:
        val = float(str(odds_val).replace("x", "").strip())
    except ValueError:
        return 1.91
    if 1.01 <= val <= 50.0:
        return val
    if val >= 100.0:
        return 1.0 + (val / 100.0)
    if val <= -100.0:
        return 1.0 + (100.0 / abs(val))
    return 1.91


def compute_ev_and_kelly(true_prob, book_odds_input, bankroll=1000.0):
    tp = _safe_float(true_prob, 0.5)
    dec_odds = american_to_decimal(book_odds_input)
    implied_prob = 1.0 / dec_odds
    ev_pct = (tp * dec_odds) - 1.0
    edge_pct = tp - implied_prob
    b = dec_odds - 1.0
    full_kelly = max(0.0, ((b * tp) - (1.0 - tp)) / max(b, 0.01))
    quarter_kelly_pct = full_kelly * 0.25
    rec_stake = round(bankroll * quarter_kelly_pct, 2)
    return {
        "dec_odds": round(dec_odds, 2),
        "implied_prob": implied_prob,
        "edge_pct": edge_pct,
        "ev_pct": ev_pct,
        "kelly_pct": quarter_kelly_pct,
        "rec_stake": rec_stake,
    }


def _build_scout_why(
    sport, player, stat_col, line, proj, over_prob,
    def_mult, script_mult, consistency, recent_avg, season_avg,
    flags_list, opponent, breakdown
):
    reasons = []
    if season_avg > 0:
        diff_pct = (recent_avg - season_avg) / season_avg
        if diff_pct >= 0.12:
            reasons.append(
                f"surging recent form ({recent_avg:.1f} vs {season_avg:.1f} baseline, +{diff_pct:.0%})"
            )
        elif diff_pct <= -0.12:
            reasons.append(
                f"cooled recent volume ({recent_avg:.1f} vs {season_avg:.1f} baseline)"
            )
        else:
            reasons.append(f"steady {recent_avg:.1f} recent average across {breakdown}")

    if def_mult >= 1.07:
        reasons.append(
            f"{opponent} allows +{(def_mult - 1.0):.0%} above league average to this role"
        )
    elif def_mult <= 0.93:
        reasons.append(
            f"tough {opponent} defense ({(1.0 - def_mult):.0%} below average allowed)"
        )

    clean_flags = [f for f in flags_list if f != "Clean Environment"]
    if clean_flags:
        reasons.append("key adjustments: " + ", ".join(clean_flags))

    if stat_col == "anytime_td":
        reasons.append(f"scored a TD in {consistency:.0%} of his last 10 healthy games")
    elif consistency >= 0.70:
        reasons.append(f"high floor ({consistency:.0%} consistency rate over last 10 games)")

    joined = "; ".join(reasons) if reasons else f"balanced volume & matchup ({breakdown})"
    if stat_col == "anytime_td":
        return (
            f"Model gives {player} a {over_prob:.1%} chance to score "
            f"({proj:.2f} exp. TDs) due to {joined}."
        )
    return (
        f"Model projects {proj:.1f} {stat_col} ({over_prob:.1%} OVER {line}) "
        f"driven by {joined}."
    )


def fetch_stadium_kickoff_weather(home_team, gameday_str, gametime_str="13:00"):
    lat, lon, roof = NFL_STADIUMS.get(home_team, (39.8, -98.5, "outdoors"))
    if roof in ["dome", "closed"]:
        return {
            "roof": roof,
            "temp": 70.0,
            "wind": 0.0,
            "gusts": 0.0,
            "precip_mm": 0.0,
            "snow_cm": 0.0,
            "severity": "Dome (Controlled)",
            "is_bad_weather": False,
        }

    try:
        target_date = str(gameday_str).strip()[:10]
        if not target_date or target_date == "nan":
            target_date = datetime.now().strftime("%Y-%m-%d")
        hour_int = 13
        if gametime_str and ":" in str(gametime_str):
            hour_int = int(str(gametime_str).split(":")[0])

        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,precipitation,snowfall,wind_speed_10m,wind_gusts_10m"
            f"&temperature_unit=fahrenheit&wind_speed_unit=mph"
            f"&timezone=America%2FNew_York&start_date={target_date}&end_date={target_date}"
        )
        resp = requests.get(url, timeout=6).json()
        hourly = resp.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            raise ValueError("No hourly weather returned")

        idx = min(max(hour_int, 0), len(times) - 1)
        temp = float(hourly["temperature_2m"][idx])
        wind = float(hourly["wind_speed_10m"][idx])
        gusts = float(hourly["wind_gusts_10m"][idx])
        precip = float(hourly["precipitation"][idx])
        snow = float(hourly["snowfall"][idx])

        alerts = []
        is_bad = False
        if snow > 0.05:
            alerts.append(f"❄️ Snow ({snow:.1f}cm)")
            is_bad = True
        elif precip >= 0.5:
            alerts.append(f"🌧️ Rain ({precip:.1f}mm)")
            is_bad = True
        if wind >= 15.0 or gusts >= 23.0:
            alerts.append(f"💨 Wind {wind:.0f}mph (Gusts {gusts:.0f})")
            is_bad = True
        if temp <= 28.0:
            alerts.append(f"🥶 Freezing {temp:.0f}°F")
            is_bad = True

        sev = " | ".join(alerts) if alerts else f"☀️ Clear ({temp:.0f}°F, {wind:.0f}mph)"
        return {
            "roof": roof,
            "temp": temp,
            "wind": wind,
            "gusts": gusts,
            "precip_mm": precip,
            "snow_cm": snow,
            "severity": sev,
            "is_bad_weather": is_bad,
        }
    except Exception:
        return {
            "roof": roof,
            "temp": 62.0,
            "wind": 6.0,
            "gusts": 10.0,
            "precip_mm": 0.0,
            "snow_cm": 0.0,
            "severity": "Outdoors (Forecast Pending)",
            "is_bad_weather": False,
        }


def fetch_live_vegas_odds(api_key, sport_key="americanfootball_nfl"):
    if not api_key or not str(api_key).strip():
        return {}
    odds_map = {}
    try:
        url = (
            f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
            f"?apiKey={api_key.strip()}&regions=us&markets=h2h,totals&oddsFormat=american"
        )
        data = requests.get(url, timeout=8).json()
        if not isinstance(data, list):
            return {}
        for ev in data:
            h_team = ev.get("home_team", "")
            a_team = ev.get("away_team", "")
            bms = ev.get("bookmakers", [])
            if not bms:
                continue
            mkts = {m["key"]: m["outcomes"] for m in bms[0].get("markets", [])}
            h2h = {o["name"]: o["price"] for o in mkts.get("h2h", [])}
            tots = mkts.get("totals", [])
            tot_pt = tots[0]["point"] if tots else None
            odds_map[f"{a_team} @ {h_team}"] = {
                "home_ml": h2h.get(h_team),
                "away_ml": h2h.get(a_team),
                "total": tot_pt,
            }
    except Exception:
        pass
    return odds_map


def fetch_live_dk_salaries(sport="NFL"):
    headers = {"User-Agent": "Mozilla/5.0"}
    salaries, dk_ids, slate_players = {}, {}, set()
    try:
        lobby_url = f"https://www.draftkings.com/lobby/getcontests?sport={sport}"
        lobby = requests.get(lobby_url, headers=headers, timeout=8).json()
        draft_groups = lobby.get("DraftGroups", [])
        if not draft_groups:
            return salaries, dk_ids, slate_players

        classic_groups = [
            dg for dg in draft_groups
            if str(dg.get("ContestTypeId", "")) in ["21", "70", ""]
            and dg.get("GameCount", 0) >= 2
        ] or draft_groups
        main_dg = max(classic_groups, key=lambda x: x.get("GameCount", 0))
        dg_id = main_dg.get("DraftGroupId")
        if not dg_id:
            return salaries, dk_ids, slate_players

        d_url = f"https://api.draftkings.com/draftgroups/v1/draftgroups/{dg_id}/draftables"
        d_data = requests.get(d_url, headers=headers, timeout=8).json()
        for item in d_data.get("draftables", []):
            disp_name = str(item.get("displayName", "")).strip()
            sal = item.get("salary")
            dk_id = item.get("draftableId")
            team_abbr = str(item.get("teamAbbreviation", "")).strip()
            pos = str(item.get("position", "")).strip()
            if disp_name and sal:
                norm = _norm_name(disp_name)
                salaries[norm] = int(sal)
                dk_ids[norm] = f"{disp_name} ({dk_id})" if dk_id else disp_name
                slate_players.add(norm)
                if pos == "DST" and team_abbr:
                    t_norm = _norm_name(team_abbr)
                    dst_norm = _norm_name(f"{team_abbr} DST")
                    salaries[t_norm] = int(sal)
                    salaries[dst_norm] = int(sal)
                    dk_ids[dst_norm] = f"{disp_name} ({dk_id})" if dk_id else disp_name
                    slate_players.update({t_norm, dst_norm})
    except Exception:
        pass
    return salaries, dk_ids, slate_players


def _parse_uploaded_dfs_csv(custom_csv_df):
    csv_salaries, csv_ids = {}, {}
    if custom_csv_df is None or custom_csv_df.empty:
        return csv_salaries, csv_ids

    for _, row in custom_csv_df.iterrows():
        nm = str(row.get("Name", row.get("Nickname", ""))).strip()
        if (not nm or nm.lower() == "nan") and "First Name" in row and "Last Name" in row:
            nm = f"{row['First Name']} {row['Last Name']}".strip()
        if not nm or nm.lower() == "nan":
            continue

        norm_nm = _norm_name(nm)
        sal_val = int(pd.to_numeric(row.get("Salary", 5000), errors="coerce") or 5000)
        csv_salaries[norm_nm] = sal_val

        if "Name + ID" in row and pd.notna(row["Name + ID"]):
            csv_ids[norm_nm] = str(row["Name + ID"])
        elif "Id" in row and pd.notna(row["Id"]):
            csv_ids[norm_nm] = f"{nm} ({row['Id']})"
        else:
            csv_ids[norm_nm] = nm

        pos_val = str(row.get("Position", "")).strip().upper()
        team_val = str(row.get("TeamAbbrev", row.get("Team", ""))).strip()
        if pos_val in ["D", "DST", "DEF"] and team_val:
            csv_salaries[_norm_name(team_val)] = sal_val
            csv_salaries[_norm_name(f"{team_val} DST")] = sal_val
            csv_ids[_norm_name(f"{team_val} DST")] = csv_ids[norm_nm]

    return csv_salaries, csv_ids


def generate_100_500_report(df_2yr, sort_cols, target_col, threshold, entity_mask=None):
    if target_col in ["anytime_td", "rush_rec_yards"] and target_col not in df_2yr.columns:
        df_2yr = _ensure_nfl_derived_cols(df_2yr)
    sub = df_2yr[entity_mask].copy() if entity_mask is not None else df_2yr.copy()
    sub = sub.sort_values(sort_cols).dropna(subset=[target_col])

    results = {}
    for window in [100, 500]:
        sample = sub.tail(window).copy()
        n = len(sample)
        if n == 0:
            results[window] = {"n": 0, "raw_rate": 0.0, "weighted_rate": 0.0, "hits": 0}
            continue

        hits_arr = (sample[target_col].values > threshold).astype(float)
        weights = np.exp(np.linspace(-1.9, 0.0, n))
        weights /= weights.sum()

        results[window] = {
            "n": n,
            "hits": int(hits_arr.sum()),
            "raw_rate": float(hits_arr.mean()),
            "weighted_rate": float(np.sum(hits_arr * weights)),
        }
    return results


# =====================================================================
#                        NFL DATA & ENGINE LOADER
# =====================================================================
def build_nfl_context():
    print("\nLoading NFL 2-year data, live rosters, depth charts, weather & IR/injuries...")
    current_season = nfl.get_current_season()
    current_week = nfl.get_current_week()
    seasons = [current_season - 1, current_season]

    player_stats = nfl.load_player_stats(seasons).to_pandas()
    schedules = nfl.load_schedules(seasons).to_pandas()

    reg_stats = player_stats[player_stats["season_type"] == "REG"].copy()
    reg_stats["sort_key"] = reg_stats["season"] * 100 + reg_stats["week"]
    team_col = "team" if "team" in reg_stats.columns else "recent_team"
    reg_stats = _ensure_nfl_derived_cols(reg_stats)

    def compute_dfs_points(df):
        def get_col(*names):
            for name in names:
                if name in df.columns:
                    return df[name].fillna(0)
            return pd.Series(0.0, index=df.index)

        pass_yds = get_col("passing_yards")
        pass_tds = get_col("passing_tds")
        ints = get_col("passing_interceptions", "interceptions")
        rush_yds = get_col("rushing_yards")
        rush_tds = get_col("rushing_tds")
        rec = get_col("receptions")
        rec_yds = get_col("receiving_yards")
        rec_tds = get_col("receiving_tds")
        fumbles = get_col("rushing_fumbles_lost") + get_col("receiving_fumbles_lost")

        dk = (
            (pass_yds * 0.04) + (pass_tds * 4.0) - (ints * 1.0)
            + (rush_yds * 0.1) + (rush_tds * 6.0)
            + (rec * 1.0) + (rec_yds * 0.1) + (rec_tds * 6.0)
            - (fumbles * 1.0)
        )
        dk += np.where(pass_yds >= 300, 3.0, 0.0)
        dk += np.where(rush_yds >= 100, 3.0, 0.0)
        dk += np.where(rec_yds >= 100, 3.0, 0.0)

        fd = (
            (pass_yds * 0.04) + (pass_tds * 4.0) - (ints * 1.0)
            + (rush_yds * 0.1) + (rush_tds * 6.0)
            + (rec * 0.5) + (rec_yds * 0.1) + (rec_tds * 6.0)
            - (fumbles * 2.0)
        )
        return dk, fd

    reg_stats["dk_points"], reg_stats["fd_points"] = compute_dfs_points(reg_stats)

    starting_qbs = set()
    try:
        dc_df = nfl.load_depth_charts([current_season]).to_pandas()
        if not dc_df.empty:
            if "dt" in dc_df.columns:
                dc_df = dc_df[dc_df["dt"] == dc_df["dt"].max()]
            elif "week" in dc_df.columns:
                dc_df = dc_df[dc_df["week"] == dc_df["week"].max()]
            rank_col = (
                "pos_rank"
                if "pos_rank" in dc_df.columns
                else ("depth_team" if "depth_team" in dc_df.columns else None)
            )
            pos_col = (
                "pos_abb"
                if "pos_abb" in dc_df.columns
                else ("position" if "position" in dc_df.columns else None)
            )
            name_dc = (
                "player_name"
                if "player_name" in dc_df.columns
                else ("full_name" if "full_name" in dc_df.columns else None)
            )
            if rank_col and pos_col and name_dc:
                qb1 = dc_df[
                    (dc_df[pos_col] == "QB")
                    & (pd.to_numeric(dc_df[rank_col], errors="coerce") == 1)
                ]
                starting_qbs = {
                    _norm_name(x) for x in qb1[name_dc].dropna() if _norm_name(x)
                }
    except Exception:
        pass

    out_players = set()
    active_roster_team = {}

    try:
        rost_df = nfl.load_rosters_weekly([current_season]).to_pandas()
        if not rost_df.empty:
            rost_df = rost_df[rost_df["week"] == rost_df["week"].max()]
            r_name = "full_name" if "full_name" in rost_df.columns else "player_name"
            for _, r in rost_df.iterrows():
                nm = _norm_name(r.get(r_name, ""))
                if not nm:
                    continue
                st_val = str(r.get("status", "ACT")).strip().upper()
                if st_val in ["IR", "RES", "PUP", "NFI", "SUS", "CUT", "RET", "WAV", "INACTIVE", "OUT"]:
                    out_players.add(nm)
                elif st_val in ["ACT", "ACTIVE", ""]:
                    active_roster_team[nm] = str(r.get("team", "")).strip()
    except Exception:
        pass

    team_pos_bump = {}
    team_injury_penalty = {}
    try:
        inj_df = nfl.load_injuries([current_season]).to_pandas()
        wk_inj = inj_df[inj_df["week"] == current_week]
        if not wk_inj.empty and "report_status" in wk_inj.columns:
            bad = wk_inj[wk_inj["report_status"].isin(["Out", "Doubtful"])]
            name_c = "full_name" if "full_name" in bad.columns else "player_name"
            for _, r in bad.iterrows():
                p_name = _norm_name(r.get(name_c, ""))
                if p_name:
                    out_players.add(p_name)
                t_abbr = str(r.get("team", "")).strip()
                pos_str = str(r.get("position", "")).strip()
                hist = reg_stats[
                    (reg_stats["player_display_name"].apply(_norm_name) == p_name)
                    & (reg_stats["season"] == current_season)
                ]
                if not hist.empty and hist["dk_points"].mean() >= 10.0:
                    team_pos_bump[(t_abbr, pos_str)] = min(
                        1.14, team_pos_bump.get((t_abbr, pos_str), 1.0) + 0.07
                    )
                    pen = 3.2 if pos_str == "QB" else 1.1
                    team_injury_penalty[t_abbr] = min(
                        5.5, team_injury_penalty.get(t_abbr, 0.0) + pen
                    )
    except Exception:
        pass

    espn_abbr_map = {"WSH": "WAS", "LAR": "LA"}
    try:
        espn_inj = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries", timeout=8
        ).json()
        for team_blk in espn_inj.get("injuries", []):
            for item in team_blk.get("injuries", []):
                st_txt = str(item.get("status", "")).lower()
                type_desc = str(item.get("type", {}).get("description", "")).lower()
                if any(
                    k in st_txt or k in type_desc
                    for k in ["out", "doubtful", "injured reserve", "ir", "pup", "suspension"]
                ):
                    ath = item.get("athlete", {})
                    nm_norm = _norm_name(ath.get("displayName", ""))
                    if nm_norm:
                        out_players.add(nm_norm)
    except Exception:
        pass

    try:
        teams_resp = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams?limit=40", timeout=8
        ).json()
        for sp in teams_resp.get("sports", []):
            for lg in sp.get("leagues", []):
                for t_obj in lg.get("teams", []):
                    t_info = t_obj.get("team", {})
                    t_id = t_info.get("id")
                    t_abbr = espn_abbr_map.get(
                        t_info.get("abbreviation", ""), t_info.get("abbreviation", "")
                    )
                    if not t_id:
                        continue
                    r_resp = requests.get(
                        f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{t_id}/roster",
                        timeout=6,
                    ).json()
                    for grp in r_resp.get("athletes", []):
                        for ath in grp.get("items", []):
                            nm_norm = _norm_name(ath.get("displayName", ""))
                            if not nm_norm:
                                continue
                            st_type = str(ath.get("status", {}).get("type", "active")).lower()
                            if st_type != "active":
                                out_players.add(nm_norm)
                                active_roster_team.pop(nm_norm, None)
                            else:
                                active_roster_team[nm_norm] = t_abbr
    except Exception:
        pass

    completed_sched = schedules.dropna(subset=["home_score", "away_score"]).sort_values(
        ["season", "week"]
    )
    team_off_pts, team_def_pts, team_margin_std = {}, {}, {}
    all_teams = set(completed_sched["home_team"]).union(set(completed_sched["away_team"]))

    for t in all_teams:
        t_games = completed_sched[
            (completed_sched["home_team"] == t) | (completed_sched["away_team"] == t)
        ].tail(16)
        if t_games.empty:
            team_off_pts[t], team_def_pts[t], team_margin_std[t] = 22.0, 22.0, 11.0
            continue
        scored = np.where(t_games["home_team"] == t, t_games["home_score"], t_games["away_score"])
        allowed = np.where(t_games["home_team"] == t, t_games["away_score"], t_games["home_score"])
        margins = scored - allowed
        w = np.exp(np.linspace(-1.5, 0.0, len(t_games)))
        w /= w.sum()
        team_off_pts[t] = float(np.sum(scored * w))
        team_def_pts[t] = float(np.sum(allowed * w))
        team_margin_std[t] = float(max(np.std(margins), 8.5))

    curr_sched = schedules[schedules["season"] == current_season]
    wk_games = curr_sched[curr_sched["week"] == current_week].copy()
    matchup_map = {}

    now_et = pd.Timestamp.now(tz="America/New_York")
    today_et_str = now_et.strftime("%Y-%m-%d")

    for _, game in wk_games.iterrows():
        home, away = game["home_team"], game["away_team"]
        spread = game.get("spread_line", np.nan)
        vegas_total = game.get("total_line", np.nan)
        has_vegas = pd.notna(spread) and pd.notna(vegas_total)

        gameday_str = str(game.get("gameday", "")).strip()
        gametime_str = str(game.get("gametime", "13:00")).strip()
        weekday_str = str(game.get("weekday", "")).lower()

        wx = fetch_stadium_kickoff_weather(home, gameday_str, gametime_str)
        roof = wx["roof"]
        wind = wx["wind"]
        gusts = wx["gusts"]
        temp = wx["temp"]
        precip_mm = wx["precip_mm"]
        snow_cm = wx["snow_cm"]
        is_bad_wx = wx["is_bad_weather"]

        hour_kick = 13
        if ":" in gametime_str:
            try:
                hour_kick = int(gametime_str.split(":")[0])
            except ValueError:
                hour_kick = 13

        is_thursday = (
            ("thursday" in weekday_str)
            or ("thursday" in gameday_str.lower())
            or (gameday_str == today_et_str and now_et.weekday() == 3)
        )
        is_sunday_night = "sunday" in weekday_str and hour_kick >= 19
        is_monday_night = (
            ("monday" in weekday_str)
            or ("monday" in gameday_str.lower())
            or (gameday_str == today_et_str and now_et.weekday() == 0)
        )

        primetime_slot = "Standard"
        if is_thursday:
            primetime_slot = "TNF"
        elif is_sunday_night:
            primetime_slot = "SNF"
        elif is_monday_night:
            primetime_slot = "MNF"

        home_adj = 2.0 - team_injury_penalty.get(home, 0.0)
        away_adj = (-1.2 if is_thursday else 0.0) - team_injury_penalty.get(away, 0.0)

        comp_home_pts = (
            (team_off_pts.get(home, 22.0) + team_def_pts.get(away, 22.0)) / 2.0
        ) + (home_adj * 0.5)
        comp_away_pts = (
            (team_off_pts.get(away, 22.0) + team_def_pts.get(home, 22.0)) / 2.0
        ) + (away_adj * 0.5)

        wx_score_mult = 1.0
        if wind >= 15.0 or gusts >= 23.0:
            wx_score_mult *= 0.92
        if snow_cm > 0.05 or precip_mm >= 0.5:
            wx_score_mult *= 0.93
        if temp <= 28.0:
            wx_score_mult *= 0.96
        comp_home_pts *= wx_score_mult
        comp_away_pts *= wx_score_mult

        comp_total = comp_home_pts + comp_away_pts
        blended_total = (0.65 * comp_total + 0.35 * vegas_total) if has_vegas else comp_total

        model_home_margin = comp_home_pts - comp_away_pts
        vegas_home_margin = float(spread) if pd.notna(spread) else model_home_margin
        blended_home_margin = (
            (0.70 * model_home_margin + 0.30 * vegas_home_margin)
            if has_vegas
            else model_home_margin
        )

        home_spread = -blended_home_margin
        away_spread = -home_spread
        comb_vol = np.sqrt(
            (team_margin_std.get(home, 11.0) ** 2 + team_margin_std.get(away, 11.0) ** 2) / 2.0
        )
        if blended_total >= 47.5:
            comb_vol *= 1.12

        margin_sims = np.random.normal(blended_home_margin, comb_vol, N_SIMS).astype(np.float32)
        home_win_prob = float(np.mean(margin_sims > 0.0))
        away_win_prob = 1.0 - home_win_prob
        blowout_prob = float(np.mean(np.abs(margin_sims) >= 14.0))
        sneaky_blowout = (abs(home_spread) <= 4.0) and (blowout_prob >= 0.32)

        for team, opp, t_spread, t_pts, is_home, w_prob in [
            (home, away, home_spread, comp_home_pts, True, home_win_prob),
            (away, home, away_spread, comp_away_pts, False, away_win_prob),
        ]:
            matchup_map[team] = {
                "opponent": opp,
                "is_home": is_home,
                "home_team": home,
                "away_team": away,
                "gameday": gameday_str,
                "gametime": gametime_str,
                "team_spread": float(t_spread),
                "total_line": float(blended_total),
                "comp_total": float(comp_total),
                "team_proj_pts": float(t_pts),
                "win_prob": float(w_prob),
                "home_win_prob": float(home_win_prob),
                "away_win_prob": float(away_win_prob),
                "proj_home_pts": float(comp_home_pts),
                "proj_away_pts": float(comp_away_pts),
                "has_vegas": has_vegas,
                "game_label": f"{away} @ {home}",
                "blowout_prob": blowout_prob,
                "sneaky_blowout": sneaky_blowout,
                "roof": roof,
                "wind": wind,
                "gusts": gusts,
                "temp": temp,
                "precip_mm": precip_mm,
                "snow_cm": snow_cm,
                "wx_severity": wx["severity"],
                "is_bad_weather": is_bad_wx,
                "is_thursday": is_thursday,
                "is_sunday_night": is_sunday_night,
                "is_monday_night": is_monday_night,
                "primetime_slot": primetime_slot,
            }

    try:
        tz_today = now_et.strftime("%Y%m%d")
        sb = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={tz_today}",
            timeout=8,
        ).json()
        for ev in sb.get("events", []):
            comp = ev["competitions"][0]
            comps = comp["competitors"]
            h_abbr = espn_abbr_map.get(
                comps[0]["team"]["abbreviation"], comps[0]["team"]["abbreviation"]
            )
            a_abbr = espn_abbr_map.get(
                comps[1]["team"]["abbreviation"], comps[1]["team"]["abbreviation"]
            )
            if now_et.weekday() == 3:
                for t_code in [h_abbr, a_abbr]:
                    if t_code in matchup_map:
                        matchup_map[t_code]["is_thursday"] = True
                        matchup_map[t_code]["primetime_slot"] = "TNF"
            elif now_et.weekday() == 0:
                for t_code in [h_abbr, a_abbr]:
                    if t_code in matchup_map:
                        matchup_map[t_code]["is_monday_night"] = True
                        matchup_map[t_code]["primetime_slot"] = "MNF"
    except Exception:
        pass

    def_lookup = {}
    all_stats = [
        "passing_yards", "rushing_yards", "receiving_yards", "rush_rec_yards",
        "receptions", "passing_tds", "rushing_tds", "receiving_tds",
        "anytime_td", "dk_points", "fd_points",
    ]
    for pos in ["QB", "RB", "WR", "TE"]:
        pos_df = reg_stats[reg_stats["position"] == pos]
        for stat in all_stats:
            if stat not in pos_df.columns:
                continue
            game_totals = (
                pos_df.groupby(["opponent_team", "season", "week", "sort_key"])[stat]
                .sum()
                .reset_index()
                .sort_values("sort_key")
            )
            league_avg = game_totals.tail(160)[stat].mean()
            if pd.isna(league_avg) or league_avg == 0:
                continue
            for opp, grp in game_totals.groupby("opponent_team"):
                recent_grp = grp.tail(12)
                w = np.exp(np.linspace(-1.4, 0.0, len(recent_grp)))
                w /= w.sum()
                def_lookup[(opp, pos, stat)] = float(np.sum(recent_grp[stat].values * w)) / league_avg

    return {
        "season": current_season,
        "week": current_week,
        "reg_stats": reg_stats,
        "team_col": team_col,
        "wk_games": wk_games,
        "matchup_map": matchup_map,
        "def_lookup": def_lookup,
        "out_players": out_players,
        "team_pos_bump": team_pos_bump,
        "starting_qbs": starting_qbs,
        "active_roster_team": active_roster_team,
    }


def get_nfl_weather_report(nfl_ctx):
    matchup_map = nfl_ctx.get("matchup_map", {})
    seen = set()
    rows = []
    for team, info in matchup_map.items():
        lbl = info["game_label"]
        if lbl in seen:
            continue
        seen.add(lbl)
        home = info.get("home_team", team)
        h_info = matchup_map.get(home, info)
        impact = (
            "Downgrade Passing/WRs • Upgrade RBs"
            if h_info.get("is_bad_weather")
            else "Neutral / Clean Conditions"
        )
        rows.append({
            "Matchup": lbl,
            "Slot": h_info.get("primetime_slot", "Standard"),
            "Kickoff": f"{h_info.get('gameday', '')} {h_info.get('gametime', '')}".strip(),
            "Stadium": f"{home} ({h_info.get('roof', 'outdoors').title()})",
            "Forecast": h_info.get("wx_severity", "Clear"),
            "Temp (°F)": round(_safe_float(h_info.get("temp", 65.0), 65.0), 0),
            "Wind (mph)": round(_safe_float(h_info.get("wind", 0.0), 0.0), 0),
            "Gusts (mph)": round(_safe_float(h_info.get("gusts", 0.0), 0.0), 0),
            "Bad Weather": bool(h_info.get("is_bad_weather", False)),
            "Prop Impact": impact,
        })
    rows.sort(key=lambda x: (not x["Bad Weather"], -x["Wind (mph)"]))
    return rows


def simulate_nfl_games(nfl_ctx):
    matchup_map = nfl_ctx["matchup_map"]
    seen_games = set()
    results = []

    for team, info in matchup_map.items():
        g_lbl = info["game_label"]
        if g_lbl in seen_games:
            continue
        seen_games.add(g_lbl)

        home = info["home_team"]
        away = info["away_team"]
        h_prob = _safe_float(info.get("home_win_prob", 0.5), 0.5)
        a_prob = _safe_float(info.get("away_win_prob", 0.5), 0.5)

        winner, win_prob = (home, h_prob) if h_prob >= a_prob else (away, a_prob)

        flags = []
        p_slot = info.get("primetime_slot", "Standard")
        if p_slot != "Standard":
            flags.append(f"{p_slot} Primetime")
        if info.get("is_bad_weather"):
            flags.append(info.get("wx_severity", "Bad Weather"))
        if info.get("sneaky_blowout"):
            flags.append(f"Sneaky Blowout Risk {info['blowout_prob']:.0%}")
        elif _safe_float(info.get("blowout_prob", 0.0)) >= 0.36:
            flags.append(f"Blowout Risk {info['blowout_prob']:.0%}")

        results.append({
            "Matchup": g_lbl,
            "Projected Winner": winner,
            "Win Prob": win_prob,
            "Fair Moneyline": prob_to_american_odds(win_prob),
            "Fair Payout": f"{round(1.0 / max(win_prob, 0.01), 2):.2f}x",
            "Proj Score": f"{away} {info['proj_away_pts']:.1f} - {home} {info['proj_home_pts']:.1f}",
            "Home Win %": f"{h_prob:.1%}",
            "Away Win %": f"{a_prob:.1%}",
            "Primetime": p_slot,
            "Is TNF": bool(info.get("is_thursday", False)),
            "Is SNF": bool(info.get("is_sunday_night", False)),
            "Is MNF": bool(info.get("is_monday_night", False)),
            "Flags": " | ".join(flags) if flags else "Clean Environment",
        })

    results.sort(key=lambda x: x["Win Prob"], reverse=True)
    return results


def simulate_nfl_prop(
    ctx, p_logs, opponent_team, stat_col, prop_line=0.0, manual_bump=1.0, override_team=None
):
    volume_map = {
        "passing_yards": ("attempts", 8),
        "rushing_yards": ("carries", 4),
        "receiving_yards": ("targets", 2),
        "rush_rec_yards": ("touches", 6),
        "receptions": ("targets", 2),
    }
    team_col = ctx["team_col"]
    if stat_col in ["anytime_td", "rush_rec_yards"] and (
        stat_col not in p_logs.columns or "touches" not in p_logs.columns
    ):
        p_logs = _ensure_nfl_derived_cols(p_logs)

    recent = p_logs.sort_values("sort_key").tail(15).copy()
    full_name = recent["player_display_name"].iloc[-1]
    position = recent["position"].iloc[-1]
    player_team = override_team or recent[team_col].iloc[-1]

    if stat_col in volume_map:
        vol_col, min_vol = volume_map[stat_col]
        healthy = recent[recent[vol_col] >= min_vol].tail(12).copy()
        if len(healthy) < 4:
            healthy = recent.tail(12).copy()
    else:
        healthy = recent.tail(12).copy()

    h10 = healthy.tail(10)
    if stat_col == "anytime_td":
        consistency = float(np.mean(h10["anytime_td"] >= 1.0)) if not h10.empty else 0.0
    else:
        mean_10 = _safe_float(h10[stat_col].mean(), 0.0) if not h10.empty else 0.0
        consistency = float(np.mean(h10[stat_col] >= (mean_10 * 0.85))) if not h10.empty else 0.5

    recent_avg = _safe_float(healthy[stat_col].tail(4).mean(), 0.0) if not healthy.empty else 0.0
    season_avg = _safe_float(healthy[stat_col].mean(), 0.0) if not healthy.empty else 0.0

    def_mult = _safe_float(ctx["def_lookup"].get((opponent_team, position, stat_col), 1.0), 1.0)
    auto_bump = _safe_float(ctx["team_pos_bump"].get((player_team, position), 1.0), 1.0) * manual_bump
    game_info = ctx["matchup_map"].get(player_team)

    weather_mult = 1.0
    blowout_prob = 0.25
    sneaky_blowout = False
    flags = []

    if game_info and game_info["opponent"] == opponent_team:
        comp_total = _safe_float(game_info.get("comp_total", 44.0), 44.0)
        team_spread = _safe_float(game_info.get("team_spread", 0.0), 0.0)
        blowout_prob = _safe_float(game_info.get("blowout_prob", 0.25), 0.25)
        sneaky_blowout = bool(game_info.get("sneaky_blowout", False))

        total_factor = 1.0 + ((comp_total - 44.0) * 0.0055)
        if stat_col == "anytime_td":
            total_factor = 1.0 + ((comp_total - 44.0) * 0.011)
            script_factor = 1.0 + (team_spread * 0.008)
        elif stat_col == "rushing_yards":
            script_factor = 1.0 + (-team_spread * 0.006)
        elif stat_col == "rush_rec_yards":
            script_factor = 1.0 + (abs(team_spread) * 0.002)
        else:
            script_factor = 1.0 + (team_spread * 0.005)

        wind_spd = _safe_float(game_info.get("wind", 0.0), 0.0)
        gust_spd = _safe_float(game_info.get("gusts", 0.0), 0.0)
        snow_cm = _safe_float(game_info.get("snow_cm", 0.0), 0.0)
        precip_mm = _safe_float(game_info.get("precip_mm", 0.0), 0.0)
        temp_f = _safe_float(game_info.get("temp", 65.0), 65.0)
        roof_type = str(game_info.get("roof", "outdoors")).lower()

        if roof_type not in ["dome", "closed"]:
            if wind_spd >= 15.0 or gust_spd >= 23.0:
                if stat_col in ["passing_yards", "receiving_yards", "receptions", "passing_tds"]:
                    weather_mult *= 0.88 if wind_spd >= 20.0 else 0.92
                    flags.append(f"💨 Wind {wind_spd:.0f}mph (-Pass)")
                elif stat_col in ["rushing_yards", "rushing_tds"]:
                    weather_mult *= 1.07
                    flags.append(f"💨 Wind {wind_spd:.0f}mph (+7% Rush)")
                elif stat_col == "rush_rec_yards":
                    weather_mult *= 1.03
                    flags.append(f"💨 Wind {wind_spd:.0f}mph (+3% Scrimmage)")
            if snow_cm > 0.05 or precip_mm >= 0.5:
                wx_tag = "❄️ Snow" if snow_cm > 0.05 else "🌧️ Rain"
                if stat_col in ["passing_yards", "receiving_yards", "receptions", "passing_tds"]:
                    weather_mult *= 0.91
                    flags.append(f"{wx_tag} (-9% Pass)")
                elif stat_col in ["rushing_yards", "rushing_tds", "rush_rec_yards"]:
                    weather_mult *= 1.04
                    flags.append(f"{wx_tag} (+4% Rush/Touch)")
            if temp_f <= 28.0 and stat_col in ["passing_yards", "receiving_yards"]:
                weather_mult *= 0.95
                flags.append(f"🥶 {temp_f:.0f}°F (-5%)")

        if game_info.get("is_thursday") and not game_info.get("is_home"):
            weather_mult *= 0.96
            flags.append("TNF Road (-4%)")
        elif game_info.get("is_sunday_night"):
            flags.append("SNF Primetime")
        elif game_info.get("is_monday_night"):
            flags.append("MNF Primetime")

        blowout_penalty = 1.0
        if blowout_prob >= 0.35:
            if stat_col in ["passing_yards", "receiving_yards", "receptions"] and team_spread <= -7.0:
                blowout_penalty = 0.93
            flags.append(f"{'SNEAKY ' if sneaky_blowout else ''}BLOWOUT RISK {blowout_prob:.0%}")

        if auto_bump > 1.0:
            flags.append(f"Teammate Out Bump {auto_bump:.2f}x")

        script_mult = float(
            np.clip(
                total_factor * script_factor * weather_mult * blowout_penalty * auto_bump,
                0.72,
                1.30,
            )
        )
        script_note = (
            f"Proj Total: {comp_total:.1f} | Spread: {player_team} {team_spread:+.1f} | "
            f"Weather: {game_info.get('wx_severity', 'Clear')}"
        )
    else:
        comp_total = 44.0
        script_mult = float(np.clip(auto_bump, 0.85, 1.25))
        script_note = "Game Total Est: 44.0 pts"

    if stat_col == "anytime_td":
        ewm_td = _safe_float(healthy["anytime_td"].ewm(span=6).mean().iloc[-1], 0.15)
        season_td = _safe_float(healthy["anytime_td"].mean(), 0.15)
        base_lambda = max(0.04, 0.65 * ewm_td + 0.35 * season_td)
        adj_lambda = float(np.clip(base_lambda * def_mult * script_mult, 0.03, 1.65))
        sims = np.random.poisson(adj_lambda, N_SIMS).astype(np.float32)
        breakdown = f"{adj_lambda:.2f} expected TDs"
        proj_val = adj_lambda
        floor_val = float(np.percentile(sims, 20))
        ceil_val = float(np.percentile(sims, 80))
    elif stat_col in volume_map:
        vol_col, _ = volume_map[stat_col]
        ewm_vol = _safe_float(healthy[vol_col].ewm(span=4).mean().iloc[-1], 5.0)
        vol_std = max(_safe_float(healthy[vol_col].std(), 1.5), 1.0)

        eff_series = (healthy[stat_col] / healthy[vol_col].replace(0, np.nan)).dropna()
        ewm_eff = (
            _safe_float(eff_series.ewm(span=4).mean().iloc[-1], 1.0)
            if not eff_series.empty
            else 1.0
        )
        eff_std = max(_safe_float(eff_series.std(), 0.15), 0.05) if not eff_series.empty else 0.15

        adj_vol = ewm_vol * script_mult
        adj_eff = ewm_eff * def_mult

        sim_vol = np.clip(np.random.normal(adj_vol, vol_std, N_SIMS).astype(np.float32), 0, None)
        sim_eff = np.clip(np.random.normal(adj_eff, eff_std, N_SIMS).astype(np.float32), 0, None)
        sims = sim_vol * sim_eff
        unit_lbl = "touches" if vol_col == "touches" else vol_col[:-1]
        breakdown = f"{adj_vol:.1f} {vol_col} x {adj_eff:.2f} yds/{unit_lbl}"
        proj_val = _safe_float(np.median(sims), 0.0)
        floor_val = _safe_float(np.percentile(sims, 20), 0.0)
        ceil_val = _safe_float(np.percentile(sims, 80), 0.0)
    else:
        ewm_avg = _safe_float(healthy[stat_col].ewm(span=4).mean().iloc[-1], 5.0)
        stat_std = max(_safe_float(healthy[stat_col].std(), 1.0), 0.5)
        adj_avg = ewm_avg * def_mult * script_mult
        sims = np.clip(np.random.normal(adj_avg, stat_std, N_SIMS).astype(np.float32), 0, None)
        breakdown = f"{adj_avg:.2f} weighted avg"
        proj_val = _safe_float(np.median(sims), 0.0)
        floor_val = _safe_float(np.percentile(sims, 20), 0.0)
        ceil_val = _safe_float(np.percentile(sims, 80), 0.0)

    over_prob = _safe_float(np.mean(sims > prop_line), 0.0)
    fair_mult = round(1.0 / over_prob, 2) if over_prob > 0.01 else 99.0
    why_text = _build_scout_why(
        "NFL", full_name, stat_col, prop_line, proj_val, over_prob,
        def_mult, script_mult, consistency, recent_avg, season_avg,
        flags, opponent_team, breakdown
    )

    return {
        "sport": "NFL",
        "player": full_name,
        "position": position,
        "team": player_team,
        "opponent": opponent_team,
        "game": game_info["game_label"] if game_info else f"{player_team} vs {opponent_team}",
        "is_bad_weather": bool(game_info.get("is_bad_weather", False)) if game_info else False,
        "comp_total": comp_total,
        "blowout_prob": blowout_prob,
        "sneaky_blowout": sneaky_blowout,
        "consistency": consistency,
        "flags": " | ".join(flags) if flags else "Clean Environment",
        "why_text": why_text,
        "stat": stat_col,
        "line": prop_line,
        "proj": proj_val,
        "floor": floor_val,
        "ceiling": ceil_val,
        "over_prob": over_prob,
        "under_prob": float(np.mean(sims < prop_line)),
        "fair_mult": fair_mult,
        "def_mult": def_mult,
        "script_mult": script_mult,
        "script_note": script_note,
        "breakdown": breakdown,
        "games_used": len(healthy),
    }


# =====================================================================
#      NFL DFS POOL, CLASSIC OPTIMIZER & SHOWDOWN CAPTAIN (1.5x)
# =====================================================================
def build_nfl_dfs_pool(nfl_ctx, site="DK", custom_csv_df=None):
    reg_stats = nfl_ctx["reg_stats"]
    team_col = nfl_ctx["team_col"]
    matchup_map = nfl_ctx["matchup_map"]
    out_players = nfl_ctx["out_players"]
    starting_qbs = nfl_ctx.get("starting_qbs", set())
    active_roster_team = nfl_ctx.get("active_roster_team", {})
    stat_col = "dk_points" if site == "DK" else "fd_points"

    csv_salaries, csv_ids = _parse_uploaded_dfs_csv(custom_csv_df)
    salary_source = (
        f"Uploaded {site} CSV (Exact Prices)"
        if csv_salaries
        else "Estimated Model Prices (Upload CSV for Exact Slate Prices)"
    )

    if not csv_salaries and site == "DK":
        live_sals, live_ids, _ = fetch_live_dk_salaries("NFL")
        if live_sals:
            csv_salaries, csv_ids = live_sals, live_ids
            salary_source = "Live DraftKings Main Slate (Exact Prices)"

    recent_pool = reg_stats[
        (reg_stats["season"] == nfl_ctx["season"])
        & (reg_stats["week"] >= max(1, nfl_ctx["week"] - 4))
    ]
    active_players = recent_pool[
        ["player_id", "player_display_name", "position", team_col]
    ].drop_duplicates(subset=["player_id"])

    pool = []
    for _, p in active_players.iterrows():
        p_name_raw = str(p["player_display_name"]).strip()
        p_norm = _norm_name(p_name_raw)
        if p_norm in out_players:
            continue

        if active_roster_team:
            if p_norm not in active_roster_team:
                continue
            team = active_roster_team[p_norm]
        else:
            team = p[team_col]

        pos = p["position"]
        if team not in matchup_map or pos not in ["QB", "RB", "WR", "TE"]:
            continue

        p_logs = reg_stats[reg_stats["player_id"] == p["player_id"]].sort_values("sort_key")
        if len(p_logs) < 3:
            continue

        if pos == "QB":
            recent_att = p_logs["attempts"].tail(4).mean() if "attempts" in p_logs.columns else 0
            szn_logs = p_logs[p_logs["season"] == nfl_ctx["season"]]
            last_wk = int(szn_logs["week"].max()) if not szn_logs.empty else 0
            if recent_att < 20.0 or last_wk < (nfl_ctx["week"] - 1):
                continue
        else:
            if _safe_float(p_logs[stat_col].tail(6).mean(), 0.0) < 5.5:
                continue

        opp = matchup_map[team]["opponent"]
        res = simulate_nfl_prop(nfl_ctx, p_logs, opp, stat_col, 15.0, override_team=team)
        proj_safe = _safe_float(res.get("proj", 6.0), 6.0)
        ceil_safe = _safe_float(res.get("ceiling", 10.0), 10.0)

        if csv_salaries and p_norm not in csv_salaries:
            continue

        if p_norm in csv_salaries:
            salary = csv_salaries[p_norm]
        else:
            if site == "DK":
                base_sal = {
                    "QB": 4800 + (proj_safe * 170),
                    "RB": 4200 + (proj_safe * 235),
                    "WR": 3600 + (proj_safe * 230),
                    "TE": 3000 + (proj_safe * 240),
                }[pos]
                salary = int(np.clip(round(base_sal / 100) * 100, 3200, 9500))
            else:
                base_sal = {
                    "QB": 6200 + (proj_safe * 180),
                    "RB": 5200 + (proj_safe * 255),
                    "WR": 4900 + (proj_safe * 250),
                    "TE": 4300 + (proj_safe * 255),
                }[pos]
                salary = int(np.clip(round(base_sal / 100) * 100, 4500, 10500))

        val = (proj_safe / max(salary, 1000)) * 1000.0
        team_pts = _safe_float(matchup_map[team].get("team_proj_pts", 22.0), 22.0)
        est_own = float(np.clip(((val - 1.6) * 8.5) + ((team_pts - 21.0) * 1.1), 1.5, 38.0))
        leverage_pts = float(ceil_safe * (1.0 - (est_own / 100.0) * 0.45))

        pool.append({
            "name": res["player"],
            "dk_id": csv_ids.get(p_norm, res["player"]),
            "pos": pos,
            "team": team,
            "opp": opp,
            "game": res["game"],
            "salary": salary,
            "proj": round(proj_safe, 2),
            "ceiling": round(ceil_safe, 2),
            "est_own": round(est_own, 1),
            "leverage": round(leverage_pts, 2),
            "value": round(val, 2),
            "flags": res["flags"],
            "salary_source": salary_source,
            "_is_dc_qb1": 1 if (pos == "QB" and p_norm in starting_qbs) else 0,
        })

    df_temp = pd.DataFrame(pool)
    if not df_temp.empty and "QB" in df_temp["pos"].values:
        qbs = df_temp[df_temp["pos"] == "QB"].sort_values(
            ["_is_dc_qb1", "proj"], ascending=[False, False]
        )
        qbs = qbs.drop_duplicates(subset=["team"], keep="first")
        non_qbs = df_temp[df_temp["pos"] != "QB"]
        df_temp = pd.concat([qbs, non_qbs], ignore_index=True)

    if not df_temp.empty and "_is_dc_qb1" in df_temp.columns:
        df_temp = df_temp.drop(columns=["_is_dc_qb1"])
    pool = df_temp.to_dict("records") if not df_temp.empty else []

    for team, info in matchup_map.items():
        opp = info["opponent"]
        opp_implied = (_safe_float(info["total_line"], 44.0) / 2.0) + (
            _safe_float(info["team_spread"], 0.0) / 2.0
        )
        dst_proj = float(np.clip(13.5 - (opp_implied * 0.32), 3.0, 12.0))
        dst_ceil = dst_proj + 5.5
        dst_name = f"{team} DST"
        dst_norm = _norm_name(dst_name)
        t_norm = _norm_name(team)
        if csv_salaries and dst_norm not in csv_salaries and t_norm not in csv_salaries:
            continue
        base_d = (2200 if site == "DK" else 3200) + dst_proj * 210
        sal = csv_salaries.get(
            dst_norm,
            csv_salaries.get(
                t_norm,
                int(np.clip(round(base_d / 100) * 100, 2200, 5200)),
            ),
        )
        val = (dst_proj / max(sal, 1000)) * 1000.0
        est_own = float(np.clip((val - 1.5) * 6.5, 2.0, 24.0))
        pool.append({
            "name": dst_name,
            "dk_id": csv_ids.get(dst_norm, dst_name),
            "pos": "DST",
            "team": team,
            "opp": opp,
            "game": info["game_label"],
            "salary": sal,
            "proj": round(dst_proj, 2),
            "ceiling": round(dst_ceil, 2),
            "est_own": round(est_own, 1),
            "leverage": round(dst_ceil * (1.0 - (est_own / 100.0) * 0.45), 2),
            "value": round(val, 2),
            "flags": f"Opp Implied: {opp_implied:.1f}",
            "salary_source": salary_source,
        })

    return pd.DataFrame(pool)


def optimize_nfl_dfs_lineups(
    df_pool,
    site="DK",
    mode="gpp",
    num_lineups=1,
    min_unique=2,
    max_exposure=0.65,
    stack_type="qb_1_bringback",
    no_opp_vs_dst=True,
    max_1_rb_per_team=True,
    locked_names=None,
    excluded_names=None,
):
    if df_pool.empty:
        return []

    locked_names = {_norm_name(x) for x in (locked_names or [])}
    excluded_names = {_norm_name(x) for x in (excluded_names or [])}

    salary_cap = 50000 if site == "DK" else 60000
    score_col = {"cash": "proj", "gpp": "ceiling", "leverage": "leverage"}[mode]

    n = len(df_pool)
    base_constraints = [
        LinearConstraint(df_pool["salary"].values, 0, salary_cap),
        LinearConstraint((df_pool["pos"] == "QB").astype(float).values, 1, 1),
        LinearConstraint((df_pool["pos"] == "DST").astype(float).values, 1, 1),
        LinearConstraint((df_pool["pos"] == "RB").astype(float).values, 2, 3),
        LinearConstraint((df_pool["pos"] == "WR").astype(float).values, 3, 4),
        LinearConstraint((df_pool["pos"] == "TE").astype(float).values, 1, 2),
        LinearConstraint(df_pool["pos"].isin(["RB", "WR", "TE"]).astype(float).values, 7, 7),
    ]

    lb = np.zeros(n)
    ub = np.ones(n)
    for idx, row in df_pool.iterrows():
        nm = _norm_name(row["name"])
        if nm in excluded_names:
            ub[idx] = 0.0
        elif nm in locked_names:
            lb[idx] = 1.0

    teams = df_pool["team"].unique()
    for t in teams:
        qb_t = ((df_pool["team"] == t) & (df_pool["pos"] == "QB")).astype(float).values
        pc_t = ((df_pool["team"] == t) & (df_pool["pos"].isin(["WR", "TE"]))).astype(float).values
        opp_teams = df_pool[df_pool["team"] == t]["opp"].unique()
        opp_skill = (
            (df_pool["team"].isin(opp_teams)) & (df_pool["pos"].isin(["WR", "TE", "RB"]))
        ).astype(float).values

        if stack_type in ["qb_1", "qb_1_bringback"]:
            base_constraints.append(LinearConstraint(pc_t - qb_t, 0, np.inf))
        elif stack_type in ["qb_2", "qb_2_bringback"]:
            base_constraints.append(LinearConstraint(pc_t - (2.0 * qb_t), 0, np.inf))

        if "bringback" in stack_type:
            base_constraints.append(LinearConstraint(opp_skill - qb_t, 0, np.inf))

        if no_opp_vs_dst:
            dst_t = ((df_pool["team"] == t) & (df_pool["pos"] == "DST")).astype(float).values
            if dst_t.sum() > 0 and opp_skill.sum() > 0:
                base_constraints.append(LinearConstraint(opp_skill + (7.0 * dst_t), 0, 7.0))

        if max_1_rb_per_team:
            rb_t = ((df_pool["team"] == t) & (df_pool["pos"] == "RB")).astype(float).values
            if rb_t.sum() > 1:
                base_constraints.append(LinearConstraint(rb_t, 0, 1))

    lineups = []
    appearance_counts = np.zeros(n)
    max_appearances = max(1, int(np.ceil(num_lineups * max_exposure)))

    for lu_idx in range(num_lineups):
        cur_ub = ub.copy()
        if lu_idx > 0:
            for i in range(n):
                if lb[i] < 0.5 and appearance_counts[i] >= max_appearances:
                    cur_ub[i] = 0.0

        res_opt = milp(
            c=-df_pool[score_col].values,
            integrality=np.ones(n),
            bounds=Bounds(lb, cur_ub),
            constraints=base_constraints,
        )
        if not res_opt.success:
            break

        sel_mask = res_opt.x > 0.5
        appearance_counts[sel_mask] += 1

        chosen = df_pool[sel_mask].copy()
        chosen["order"] = chosen["pos"].map({"QB": 1, "RB": 2, "WR": 3, "TE": 4, "DST": 5})
        chosen = chosen.sort_values(["order", "proj"], ascending=[True, False]).reset_index(drop=True)

        counts = {"QB": 0, "RB": 0, "WR": 0, "TE": 0, "DST": 0}
        limits = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "DST": 1}
        slots = []
        for _, r in chosen.iterrows():
            p = r["pos"]
            counts[p] += 1
            slots.append("FLEX" if counts[p] > limits[p] else p)
        chosen["slot"] = slots
        lineups.append(chosen)

        prev_vec = sel_mask.astype(float)
        base_constraints.append(LinearConstraint(prev_vec, 0, 9 - min_unique))

    return lineups


def optimize_nfl_showdown_lineups(
    df_pool,
    game_label,
    mode="gpp",
    num_lineups=3,
    min_unique=1,
    locked_names=None,
    excluded_names=None,
):
    g_pool = df_pool[df_pool["game"] == game_label].copy().reset_index(drop=True)
    if len(g_pool) < 6:
        return []

    locked_names = {_norm_name(x) for x in (locked_names or [])}
    excluded_names = {_norm_name(x) for x in (excluded_names or [])}
    score_col = {"cash": "proj", "gpp": "ceiling", "leverage": "leverage"}[mode]

    expanded = []
    for pid, r in g_pool.iterrows():
        nm = _norm_name(r["name"])
        if nm in excluded_names:
            continue
        for slot_type, mult in [("CPT", 1.5), ("FLEX", 1.0)]:
            expanded.append({
                "pid": pid,
                "slot": slot_type,
                "name": r["name"],
                "pos": r["pos"],
                "team": r["team"],
                "game": r["game"],
                "salary": int(round((r["salary"] * mult) / 100) * 100),
                "proj": round(r["proj"] * mult, 2),
                "ceiling": round(r["ceiling"] * mult, 2),
                "leverage": round(r["leverage"] * mult, 2),
                "est_own": r["est_own"],
                "value": round((r["proj"] * mult) / max(r["salary"] * mult / 1000.0, 1.0), 2),
                "flags": r["flags"],
                "is_locked": nm in locked_names,
            })

    exp_df = pd.DataFrame(expanded)
    if exp_df.empty:
        return []

    n = len(exp_df)
    constraints = [
        LinearConstraint(exp_df["salary"].values, 0, 50000),
        LinearConstraint((exp_df["slot"] == "CPT").astype(float).values, 1, 1),
        LinearConstraint((exp_df["slot"] == "FLEX").astype(float).values, 5, 5),
    ]
    for pid in exp_df["pid"].unique():
        p_vec = (exp_df["pid"] == pid).astype(float).values
        constraints.append(LinearConstraint(p_vec, 0, 1))
        if exp_df[exp_df["pid"] == pid]["is_locked"].any():
            constraints.append(LinearConstraint(p_vec, 1, 1))

    for tm in exp_df["team"].unique():
        tm_vec = (exp_df["team"] == tm).astype(float).values
        constraints.append(LinearConstraint(tm_vec, 1, 5))

    lineups = []
    for _ in range(num_lineups):
        res = milp(
            c=-exp_df[score_col].values,
            integrality=np.ones(n),
            bounds=Bounds(np.zeros(n), np.ones(n)),
            constraints=constraints,
        )
        if not res.success:
            break
        sel = res.x > 0.5
        chosen = exp_df[sel].copy()
        chosen["s_ord"] = chosen["slot"].map({"CPT": 0, "FLEX": 1})
        chosen = chosen.sort_values(["s_ord", "proj"], ascending=[True, False]).reset_index(drop=True)
        lineups.append(chosen)
        constraints.append(LinearConstraint(sel.astype(float), 0, 6 - min_unique))

    return lineups


# =====================================================================
#                        NBA DATA & ENGINE LOADER
# =====================================================================
def _ensure_nba_dk_pts(df):
    if "DK_PTS" in df.columns:
        return df
    df = df.copy()
    pts = df["PTS"] if "PTS" in df.columns else 0
    reb = df["REB"] if "REB" in df.columns else 0
    ast = df["AST"] if "AST" in df.columns else 0
    fg3m = df["FG3M"] if "FG3M" in df.columns else 0
    stl = df["STL"] if "STL" in df.columns else 0
    blk = df["BLK"] if "BLK" in df.columns else 0
    tov = df["TOV"] if "TOV" in df.columns else 0

    dd_cats = (
        (pts >= 10).astype(int)
        + (reb >= 10).astype(int)
        + (ast >= 10).astype(int)
        + (stl >= 10).astype(int)
        + (blk >= 10).astype(int)
    )
    df["DK_PTS"] = (
        pts * 1.0
        + fg3m * 0.5
        + reb * 1.25
        + ast * 1.5
        + stl * 2.0
        + blk * 2.0
        - tov * 0.5
        + np.where(dd_cats >= 2, 1.5, 0.0)
        + np.where(dd_cats >= 3, 3.0, 0.0)
    )
    return df


def build_nba_context(target_date_str=None):
    if not target_date_str:
        target_date_str = datetime.now().strftime("%Y-%m-%d")

    now = datetime.now()
    start_year = now.year if now.month >= 10 else now.year - 1
    curr_szn = f"{start_year}-{str(start_year + 1)[-2:]}"
    prev_szn = f"{start_year - 1}-{str(start_year)[-2:]}"

    dfs = []
    for szn in [prev_szn, curr_szn]:
        try:
            logs = leaguegamelog.LeagueGameLog(
                season=szn,
                player_or_team_abbreviation="P",
                season_type_all_star="Regular Season",
                timeout=8,
            ).get_data_frames()[0]
            logs["SEASON_STR"] = szn
            dfs.append(logs)
        except Exception:
            pass

    if not dfs:
        for yr in [start_year, start_year + 1]:
            url = (
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
                f"espn_nba_player_boxscores/player_box_{yr}.parquet"
            )
            try:
                raw = pd.read_parquet(url)
                if "season_type" in raw.columns:
                    raw = raw[raw["season_type"] == 2]
                mapped = pd.DataFrame({
                    "PLAYER_ID": raw["athlete_id"],
                    "PLAYER_NAME": raw["athlete_display_name"],
                    "TEAM_ABBREVIATION": raw["team_abbreviation"],
                    "OPP_ABBR": raw["opponent_team_abbreviation"],
                    "GAME_ID": raw["game_id"].astype(str),
                    "GAME_DATE": pd.to_datetime(raw["game_date"], errors="coerce"),
                    "MIN": pd.to_numeric(raw["minutes"], errors="coerce").fillna(0),
                    "PTS": pd.to_numeric(raw["points"], errors="coerce").fillna(0),
                    "REB": pd.to_numeric(raw["rebounds"], errors="coerce").fillna(0),
                    "AST": pd.to_numeric(raw["assists"], errors="coerce").fillna(0),
                    "FG3M": pd.to_numeric(raw["three_point_field_goals_made"], errors="coerce").fillna(0),
                    "STL": pd.to_numeric(raw["steals"], errors="coerce").fillna(0),
                    "BLK": pd.to_numeric(raw["blocks"], errors="coerce").fillna(0),
                    "TOV": pd.to_numeric(raw["turnovers"], errors="coerce").fillna(0),
                    "FGA": pd.to_numeric(raw["field_goals_attempted"], errors="coerce").fillna(0),
                    "FTA": pd.to_numeric(raw["free_throws_attempted"], errors="coerce").fillna(0),
                    "OREB": pd.to_numeric(raw["offensive_rebounds"], errors="coerce").fillna(0),
                    "IS_HOME": raw["home_away"].astype(str).str.lower() == "home",
                })
                dfs.append(mapped)
            except Exception:
                pass

    nba_df = pd.concat(dfs, ignore_index=True)
    nba_df["GAME_DATE"] = pd.to_datetime(nba_df["GAME_DATE"])
    nba_df["MIN"] = pd.to_numeric(nba_df["MIN"], errors="coerce").fillna(0)
    if "IS_HOME" not in nba_df.columns:
        nba_df["IS_HOME"] = ~nba_df["MATCHUP"].str.contains("@", na=False)
    if "OPP_ABBR" not in nba_df.columns:
        nba_df["OPP_ABBR"] = nba_df["MATCHUP"].apply(lambda x: str(x).split()[-1].strip())

    abbr_fix = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "WSH": "WAS", "UTAH": "UTA"}
    nba_df["TEAM_ABBREVIATION"] = nba_df["TEAM_ABBREVIATION"].replace(abbr_fix)
    nba_df["OPP_ABBR"] = nba_df["OPP_ABBR"].replace(abbr_fix)

    nba_df["PRA"] = nba_df["PTS"] + nba_df["REB"] + nba_df["AST"]
    nba_df["PR"] = nba_df["PTS"] + nba_df["REB"]
    nba_df["PA"] = nba_df["PTS"] + nba_df["AST"]
    nba_df["RA"] = nba_df["REB"] + nba_df["AST"]
    nba_df = _ensure_nba_dk_pts(nba_df)

    agg_dict = {"PTS": "sum", "FGA": "sum", "FTA": "sum", "OREB": "sum", "TOV": "sum"}
    if "FG3A" in nba_df.columns:
        agg_dict["FG3A"] = "sum"

    team_agg = (
        nba_df.groupby(["TEAM_ABBREVIATION", "OPP_ABBR", "GAME_ID", "GAME_DATE"])
        .agg(agg_dict)
        .reset_index()
        .sort_values("GAME_DATE")
    )
    team_agg["POSS"] = team_agg["FGA"] + 0.44 * team_agg["FTA"] - team_agg["OREB"] + team_agg["TOV"]
    team_agg["FG3_RATE"] = (
        (team_agg["FG3A"] / team_agg["FGA"].replace(0, 1))
        if "FG3A" in team_agg.columns
        else 0.39
    )

    opp_pts_map = team_agg.set_index(["GAME_ID", "TEAM_ABBREVIATION"])["PTS"].to_dict()
    team_agg["OPP_PTS"] = team_agg.apply(
        lambda r: opp_pts_map.get((r["GAME_ID"], r["OPP_ABBR"]), r["PTS"]), axis=1
    )
    team_agg["MARGIN"] = team_agg["PTS"] - team_agg["OPP_PTS"]

    team_off_pts, team_def_pts, team_pace, team_margin_std, team_3pa_rate, team_last_date = (
        {}, {}, {}, {}, {}, {}
    )
    for t, grp in team_agg.groupby("TEAM_ABBREVIATION"):
        rec = grp.tail(20)
        w = np.exp(np.linspace(-1.6, 0.0, len(rec)))
        w /= w.sum()
        team_off_pts[t] = float(np.sum(rec["PTS"].values * w))
        team_def_pts[t] = float(np.sum(rec["OPP_PTS"].values * w))
        team_pace[t] = float(np.sum(rec["POSS"].values * w))
        team_3pa_rate[t] = float(np.sum(rec["FG3_RATE"].values * w))
        team_margin_std[t] = float(max(rec["MARGIN"].std(), 10.5))
        team_last_date[t] = grp["GAME_DATE"].max()

    league_pace = np.mean(list(team_pace.values())) if team_pace else 99.5

    team_usage_bump = {}
    team_star_out_penalty = {}
    for t, grp in nba_df.groupby("TEAM_ABBREVIATION"):
        recent_gids = grp.sort_values("GAME_DATE")["GAME_ID"].unique()
        if len(recent_gids) < 4:
            continue
        last_2_gids = set(recent_gids[-2:])
        prior_12 = grp[grp["GAME_ID"].isin(recent_gids[-14:-2])]
        for pid, p_grp in prior_12.groupby("PLAYER_ID"):
            if len(p_grp) >= 5 and p_grp["MIN"].mean() >= 27.0:
                if pid not in set(grp[grp["GAME_ID"].isin(last_2_gids)]["PLAYER_ID"]):
                    team_usage_bump[t] = min(1.12, team_usage_bump.get(t, 1.0) + 0.05)
                    team_star_out_penalty[t] = min(5.5, team_star_out_penalty.get(t, 0.0) + 2.4)

    nba_matchups = {}
    todays_games = []
    target_dt = pd.to_datetime(target_date_str)
    date_compact = target_date_str.replace("-", "")

    try:
        espn_nba_url = (
            f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_compact}"
        )
        resp = requests.get(espn_nba_url, timeout=10).json()
        for ev in resp.get("events", []):
            comp = ev["competitions"][0]
            competitors = comp["competitors"]
            home_c = next(c for c in competitors if c["homeAway"] == "home")
            away_c = next(c for c in competitors if c["homeAway"] == "away")

            home = abbr_fix.get(home_c["team"]["abbreviation"], home_c["team"]["abbreviation"])
            away = abbr_fix.get(away_c["team"]["abbreviation"], away_c["team"]["abbreviation"])
            label = f"{away} @ {home}"
            if label not in todays_games:
                todays_games.append(label)

            game_pace = (team_pace.get(home, league_pace) + team_pace.get(away, league_pace)) / 2.0
            pace_ratio = game_pace / league_pace

            home_last = team_last_date.get(home)
            away_last = team_last_date.get(away)
            home_rest = int((target_dt - home_last).days) if pd.notna(home_last) else 2
            away_rest = int((target_dt - away_last).days) if pd.notna(away_last) else 2

            home_b2b_pen = -1.6 if home_rest == 1 else (0.6 if home_rest >= 3 else 0.0)
            away_b2b_pen = -2.8 if away_rest == 1 else (0.5 if away_rest >= 3 else 0.0)

            comp_home = (
                ((team_off_pts.get(home, 114.0) + team_def_pts.get(away, 114.0)) / 2.0)
                * (0.5 + 0.5 * pace_ratio)
            ) + home_b2b_pen - team_star_out_penalty.get(home, 0.0)
            comp_away = (
                ((team_off_pts.get(away, 114.0) + team_def_pts.get(home, 114.0)) / 2.0)
                * (0.5 + 0.5 * pace_ratio)
            ) + away_b2b_pen - team_star_out_penalty.get(away, 0.0)
            comp_total = comp_home + comp_away

            exp_home_margin = comp_home - comp_away + 2.4
            comb_vol = np.sqrt(
                (team_margin_std.get(home, 12.0) ** 2 + team_margin_std.get(away, 12.0) ** 2) / 2.0
            )
            avg_3pa_rate = (team_3pa_rate.get(home, 0.39) + team_3pa_rate.get(away, 0.39)) / 2.0
            if avg_3pa_rate >= 0.41:
                comb_vol *= 1.12

            margin_sims = np.random.normal(exp_home_margin, comb_vol, N_SIMS).astype(np.float32)
            home_win_prob = float(np.mean(margin_sims > 0.0))
            away_win_prob = 1.0 - home_win_prob
            blowout_prob = float(np.mean(np.abs(margin_sims) >= 15.0))
            sneaky_blowout = (abs(exp_home_margin) <= 4.0) and (blowout_prob >= 0.32)

            for team, opp, is_home, t_pts, o_pts, d_rest, w_prob in [
                (home, away, True, comp_home, comp_away, home_rest, home_win_prob),
                (away, home, False, comp_away, comp_home, away_rest, away_win_prob),
            ]:
                nba_matchups[team] = {
                    "opponent": opp,
                    "is_home": is_home,
                    "home_team": home,
                    "away_team": away,
                    "game_label": label,
                    "comp_total": float(comp_total),
                    "team_proj_pts": float(t_pts),
                    "proj_home_pts": float(comp_home + 1.2),
                    "proj_away_pts": float(comp_away - 1.2),
                    "proj_margin": float(t_pts - o_pts + (2.4 if is_home else -2.4)),
                    "win_prob": float(w_prob),
                    "home_win_prob": float(home_win_prob),
                    "away_win_prob": float(away_win_prob),
                    "pace_ratio": float(pace_ratio),
                    "days_rest": d_rest,
                    "is_b2b": d_rest == 1,
                    "blowout_prob": blowout_prob,
                    "sneaky_blowout": sneaky_blowout,
                }
    except Exception:
        pass

    def_lookup = {}
    for stat in ["PTS", "REB", "AST", "FG3M", "STL", "BLK", "PRA", "PR", "PA", "RA", "DK_PTS"]:
        game_totals = (
            nba_df.groupby(["OPP_ABBR", "GAME_ID", "GAME_DATE"])[stat]
            .sum()
            .reset_index()
            .sort_values("GAME_DATE")
        )
        league_avg = game_totals.tail(400)[stat].mean()
        if pd.isna(league_avg) or league_avg == 0:
            continue
        for opp, grp in game_totals.groupby("OPP_ABBR"):
            rec_grp = grp.tail(20)
            w = np.exp(np.linspace(-1.5, 0.0, len(rec_grp)))
            w /= w.sum()
            def_lookup[(opp, stat)] = float(np.sum(rec_grp[stat].values * w)) / league_avg

    return {
        "curr_szn": curr_szn,
        "target_date": target_date_str,
        "nba_df": nba_df,
        "todays_games": todays_games,
        "matchup_map": nba_matchups,
        "def_lookup": def_lookup,
        "team_usage_bump": team_usage_bump,
    }


def simulate_nba_games(nba_ctx):
    matchup_map = nba_ctx["matchup_map"]
    seen_games = set()
    results = []

    for team, info in matchup_map.items():
        g_lbl = info["game_label"]
        if g_lbl in seen_games:
            continue
        seen_games.add(g_lbl)

        home = info["home_team"]
        away = info["away_team"]
        h_prob = _safe_float(info.get("home_win_prob", 0.5), 0.5)
        a_prob = _safe_float(info.get("away_win_prob", 0.5), 0.5)

        winner, win_prob = (home, h_prob) if h_prob >= a_prob else (away, a_prob)

        flags = []
        if matchup_map.get(home, {}).get("is_b2b"):
            flags.append(f"{home} on B2B")
        if matchup_map.get(away, {}).get("is_b2b"):
            flags.append(f"{away} on Road B2B")
        if _safe_float(info.get("pace_ratio", 1.0)) >= 1.03:
            flags.append(f"Fast Pace ({info['pace_ratio']:.2f}x)")
        if info.get("sneaky_blowout"):
            flags.append(f"Sneaky Blowout Risk {info['blowout_prob']:.0%}")
        elif _safe_float(info.get("blowout_prob", 0.0)) >= 0.35:
            flags.append(f"Blowout Risk {info['blowout_prob']:.0%}")

        results.append({
            "Matchup": g_lbl,
            "Projected Winner": winner,
            "Win Prob": win_prob,
            "Fair Moneyline": prob_to_american_odds(win_prob),
            "Fair Payout": f"{round(1.0 / max(win_prob, 0.01), 2):.2f}x",
            "Proj Score": f"{away} {info['proj_away_pts']:.1f} - {home} {info['proj_home_pts']:.1f}",
            "Home Win %": f"{h_prob:.1%}",
            "Away Win %": f"{a_prob:.1%}",
            "Flags": " | ".join(flags) if flags else "Rested / Clean Environment",
        })

    results.sort(key=lambda x: x["Win Prob"], reverse=True)
    return results


def simulate_nba_prop(ctx, p_logs, opponent_abbr, stat_col, prop_line=0.0, manual_bump=1.0):
    if stat_col == "DK_PTS" and "DK_PTS" not in p_logs.columns:
        p_logs = _ensure_nba_dk_pts(p_logs)

    rec_logs = p_logs.sort_values("GAME_DATE").tail(22).copy()
    full_name = rec_logs["PLAYER_NAME"].iloc[-1]
    team_abbr = rec_logs["TEAM_ABBREVIATION"].iloc[-1]

    healthy = rec_logs[rec_logs["MIN"] >= 12.0].tail(15).copy()
    if len(healthy) < 4:
        healthy = rec_logs.tail(15).copy()

    h10 = healthy.tail(10)
    mean_10 = _safe_float(h10[stat_col].mean(), 0.0) if not h10.empty else 0.0
    consistency = float(np.mean(h10[stat_col] >= (mean_10 * 0.85))) if not h10.empty else 0.5
    recent_avg = _safe_float(healthy[stat_col].tail(5).mean(), 0.0) if not healthy.empty else 0.0
    season_avg = _safe_float(healthy[stat_col].mean(), 0.0) if not healthy.empty else 0.0

    def_mult = _safe_float(ctx["def_lookup"].get((opponent_abbr, stat_col), 1.0), 1.0)
    auto_bump = _safe_float(ctx["team_usage_bump"].get(team_abbr, 1.0), 1.0) * manual_bump
    game_info = ctx["matchup_map"].get(team_abbr)

    ewm_min = _safe_float(healthy["MIN"].ewm(span=5).mean().iloc[-1], 24.0)
    min_std = max(_safe_float(healthy["MIN"].std(), 2.0), 1.5)

    rate_series = (healthy[stat_col] / healthy["MIN"].replace(0, np.nan)).dropna()
    ewm_rate = (
        _safe_float(rate_series.ewm(span=5).mean().iloc[-1], 0.5)
        if not rate_series.empty
        else 0.5
    )
    rate_std = max(_safe_float(rate_series.std(), 0.05), 0.02) if not rate_series.empty else 0.05

    flags = []
    blowout_prob = 0.25
    sneaky_blowout = False
    pace_mult = 1.0
    fatigue_mult = 1.0
    min_adj_mult = 1.0

    if game_info and game_info["opponent"] == opponent_abbr:
        comp_total = _safe_float(game_info.get("comp_total", 228.0), 228.0)
        blowout_prob = _safe_float(game_info.get("blowout_prob", 0.25), 0.25)
        sneaky_blowout = bool(game_info.get("sneaky_blowout", False))
        pace_mult = float(np.clip(_safe_float(game_info.get("pace_ratio", 1.0), 1.0), 0.92, 1.10))

        split_logs = healthy[healthy["IS_HOME"] == game_info["is_home"]]
        if len(split_logs) >= 4:
            sp_s = (split_logs[stat_col] / split_logs["MIN"].replace(0, np.nan)).dropna()
            if not sp_s.empty:
                split_rate = _safe_float(sp_s.mean(), ewm_rate)
                ewm_rate = 0.75 * ewm_rate + 0.25 * split_rate

        if game_info.get("is_b2b"):
            fatigue_mult = 0.95 if not game_info.get("is_home") else 0.975
            flags.append(f"{'Road' if not game_info.get('is_home') else 'Home'} B2B")

        if blowout_prob >= 0.34 and ewm_min >= 26.0:
            min_adj_mult = 0.92
            flags.append(f"{'SNEAKY ' if sneaky_blowout else ''}BLOWOUT RISK {blowout_prob:.0%} (-8% Min)")

        if auto_bump > 1.0:
            flags.append(f"Teammate Out Bump {auto_bump:.2f}x")

        script_note = (
            f"Proj Total: {comp_total:.1f} | Pace: {pace_mult:.2f}x | Blowout Prob: {blowout_prob:.0%}"
        )
    else:
        comp_total = 228.0
        script_note = "Comp Game Total Est: 228.0 pts"

    adj_min = ewm_min * min_adj_mult
    adj_rate = ewm_rate * def_mult * pace_mult * fatigue_mult * auto_bump

    sim_min = np.clip(np.random.normal(adj_min, min_std, N_SIMS).astype(np.float32), 0, 48.0)
    sim_rate = np.clip(np.random.normal(adj_rate, rate_std, N_SIMS).astype(np.float32), 0, None)
    sims = sim_min * sim_rate

    proj_val = _safe_float(np.median(sims), 0.0)
    floor_val = _safe_float(np.percentile(sims, 20), 0.0)
    ceil_val = _safe_float(np.percentile(sims, 80), 0.0)
    over_prob = _safe_float(np.mean(sims > prop_line), 0.0)
    fair_mult = round(1.0 / over_prob, 2) if over_prob > 0.01 else 99.0
    breakdown = f"{adj_min:.1f} mins x {adj_rate:.2f} {stat_col}/min"
    why_text = _build_scout_why(
        "NBA", full_name, stat_col, prop_line, proj_val, over_prob,
        def_mult, float(pace_mult * fatigue_mult * auto_bump), consistency,
        recent_avg, season_avg, flags, opponent_abbr, breakdown
    )

    return {
        "sport": "NBA",
        "player": full_name,
        "position": "NBA",
        "team": team_abbr,
        "opponent": opponent_abbr,
        "game": game_info["game_label"] if game_info else f"{team_abbr} vs {opponent_abbr}",
        "comp_total": comp_total,
        "blowout_prob": blowout_prob,
        "sneaky_blowout": sneaky_blowout,
        "consistency": consistency,
        "flags": " | ".join(flags) if flags else "Clean Environment",
        "why_text": why_text,
        "stat": stat_col,
        "line": prop_line,
        "proj": proj_val,
        "floor": floor_val,
        "ceiling": ceil_val,
        "over_prob": over_prob,
        "under_prob": float(np.mean(sims < prop_line)),
        "fair_mult": fair_mult,
        "def_mult": def_mult,
        "script_mult": float(pace_mult * fatigue_mult * auto_bump),
        "script_note": script_note,
        "breakdown": breakdown,
        "games_used": len(healthy),
    }


def build_nba_dfs_pool(nba_ctx, custom_csv_df=None):
    nba_df = _ensure_nba_dk_pts(nba_ctx["nba_df"])
    matchup_map = nba_ctx["matchup_map"]

    csv_salaries, _ = _parse_uploaded_dfs_csv(custom_csv_df)
    salary_source = (
        "Uploaded CSV (Exact Prices)"
        if csv_salaries
        else "Estimated Model Prices (Upload CSV for Exact Slate Prices)"
    )
    if not csv_salaries:
        live_sals, _, _ = fetch_live_dk_salaries("NBA")
        if live_sals:
            csv_salaries = live_sals
            salary_source = "Live DraftKings Main Slate (Exact Prices)"

    cutoff = nba_df["GAME_DATE"].max() - pd.Timedelta(days=14)
    active_ids = nba_df[nba_df["GAME_DATE"] >= cutoff]["PLAYER_ID"].unique()
    pool = []

    for pid in active_ids:
        p_logs = nba_df[nba_df["PLAYER_ID"] == pid].sort_values("GAME_DATE")
        t = p_logs["TEAM_ABBREVIATION"].iloc[-1]
        if t not in matchup_map or len(p_logs) < 4:
            continue
        h = p_logs[p_logs["MIN"] >= 12.0].tail(12)
        if len(h) < 4 or _safe_float(h["MIN"].mean(), 0.0) < 16.0:
            continue

        res = simulate_nba_prop(nba_ctx, p_logs, matchup_map[t]["opponent"], "DK_PTS", 25.0)
        proj_safe = _safe_float(res.get("proj", 15.0), 15.0)
        ceil_safe = _safe_float(res.get("ceiling", 22.0), 22.0)

        nm_norm = _norm_name(res["player"])
        if csv_salaries and nm_norm not in csv_salaries:
            continue

        est_sal = int(np.clip(round((3000 + proj_safe * 175) / 100) * 100, 3000, 11800))
        sal = csv_salaries.get(nm_norm, est_sal)
        val = (proj_safe / max(sal, 1000)) * 1000.0
        est_own = float(np.clip((val - 4.2) * 9.0, 2.0, 42.0))
        pool.append({
            "name": res["player"],
            "team": t,
            "opp": matchup_map[t]["opponent"],
            "game": res["game"],
            "salary": sal,
            "proj": round(proj_safe, 2),
            "ceiling": round(ceil_safe, 2),
            "est_own": round(est_own, 1),
            "leverage": round(ceil_safe * (1.0 - (est_own / 100.0) * 0.45), 2),
            "value": round(val, 2),
            "flags": res["flags"],
            "salary_source": salary_source,
        })
    return pd.DataFrame(pool)


def optimize_nba_dfs_lineups(
    df_pool,
    mode="gpp",
    num_lineups=1,
    min_unique=2,
    max_exposure=0.65,
    locked_names=None,
    excluded_names=None,
):
    if df_pool.empty:
        return []
    locked_names = {_norm_name(x) for x in (locked_names or [])}
    excluded_names = {_norm_name(x) for x in (excluded_names or [])}
    score_col = {"cash": "proj", "gpp": "ceiling", "leverage": "leverage"}[mode]

    n = len(df_pool)
    constraints = [
        LinearConstraint(df_pool["salary"].values, 0, 50000),
        LinearConstraint(np.ones(n), 8, 8),
    ]
    for g in df_pool["game"].unique():
        g_vec = (df_pool["game"] == g).astype(float).values
        constraints.append(LinearConstraint(g_vec, 0, 4))

    lb, ub = np.zeros(n), np.ones(n)
    for i, r in df_pool.iterrows():
        nm = _norm_name(r["name"])
        if nm in excluded_names:
            ub[i] = 0.0
        elif nm in locked_names:
            lb[i] = 1.0

    lineups = []
    counts = np.zeros(n)
    max_app = max(1, int(np.ceil(num_lineups * max_exposure)))

    for lu_i in range(num_lineups):
        cur_ub = ub.copy()
        if lu_i > 0:
            for i in range(n):
                if lb[i] < 0.5 and counts[i] >= max_app:
                    cur_ub[i] = 0.0
        res = milp(
            c=-df_pool[score_col].values,
            integrality=np.ones(n),
            bounds=Bounds(lb, cur_ub),
            constraints=constraints,
        )
        if not res.success:
            break
        sel = res.x > 0.5
        counts[sel] += 1
        chosen = df_pool[sel].sort_values("proj", ascending=False).reset_index(drop=True)
        chosen["slot"] = ["PG", "SG", "SF", "PF", "C", "G", "F", "UTIL"][: len(chosen)]
        lineups.append(chosen)
        constraints.append(LinearConstraint(sel.astype(float), 0, 8 - min_unique))

    return lineups