from datetime import datetime
import itertools
import os
import re
import numpy as np
import pandas as pd
import requests
import streamlit as st

import college_simulator as col_sim
import game_visualizer as g_viz
import prop_simulator as pro_sim

st.set_page_config(
    page_title="1M-Sim Multi-Sport Command Center",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 10px;
        padding: 10px 14px;
    }
    .scout-box {
        background: rgba(56, 189, 248, 0.08);
        border-left: 4px solid #38bdf8;
        padding: 10px 14px;
        border-radius: 6px;
        margin-top: 8px;
        margin-bottom: 6px;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PICKS_LOG_FILE = "tracked_picks_log.csv"


def load_tracked_picks():
    cols = [
        "Date", "Sport", "Category", "Selection", "Matchup",
        "Sim_Prob", "Book_Odds", "EV_Pct", "Rec_Stake", "Actual_Result", "Status",
    ]
    if os.path.exists(PICKS_LOG_FILE):
        try:
            df = pd.read_csv(PICKS_LOG_FILE)
            for c in cols:
                if c not in df.columns:
                    df[c] = "-" if c == "Actual_Result" else ""
            return df[cols]
        except Exception:
            pass
    return pd.DataFrame(columns=cols)


def save_tracked_pick(
    sport, category, selection, matchup, sim_prob,
    book_odds="-110", ev_pct=0.0, stake=0.0
):
    df = load_tracked_picks()
    new_row = pd.DataFrame([{
        "Date": datetime.now().strftime("%Y-%m-%d"),
        "Sport": sport,
        "Category": category,
        "Selection": selection,
        "Matchup": matchup,
        "Sim_Prob": round(float(sim_prob) * 100.0, 1),
        "Book_Odds": str(book_odds),
        "EV_Pct": round(float(ev_pct) * 100.0, 1),
        "Rec_Stake": round(float(stake), 2),
        "Actual_Result": "Awaiting Final",
        "Status": "Pending",
    }])
    df = pd.concat([new_row, df], ignore_index=True)
    df.to_csv(PICKS_LOG_FILE, index=False)


def _fetch_espn_boxscore_stats(sport_path, dt_str):
    winners = set()
    player_stats = {}
    sep = "&" if "?" in sport_path else "?"
    try:
        sb = requests.get(f"{sport_path}{sep}dates={dt_str}", timeout=8).json()
        for ev in sb.get("events", []):
            ev_id = ev.get("id")
            comp = ev["competitions"][0]
            if not comp.get("status", {}).get("type", {}).get("completed"):
                continue
            for c in comp["competitors"]:
                if c.get("winner"):
                    winners.add(c["team"]["abbreviation"].upper())
                    winners.add(c["team"]["displayName"].upper())

            if ev_id and ("football/nfl" in sport_path or "basketball/nba" in sport_path):
                base_api = sport_path.split("/scoreboard")[0]
                summ = requests.get(f"{base_api}/summary?event={ev_id}", timeout=8).json()
                for team_box in summ.get("boxscore", {}).get("players", []):
                    for stat_grp in team_box.get("statistics", []):
                        grp_name = str(stat_grp.get("name", "")).lower()
                        labels = [str(x).upper() for x in stat_grp.get("labels", [])]
                        for ath_row in stat_grp.get("athletes", []):
                            raw_nm = ath_row.get("athlete", {}).get("displayName", "")
                            ath_name = pro_sim._norm_name(raw_nm)
                            if not ath_name:
                                continue
                            p_dict = player_stats.setdefault(ath_name, {})
                            vals = ath_row.get("stats", [])
                            for lbl, val in zip(labels, vals):
                                try:
                                    num = float(str(val).split("/")[0].split("-")[0])
                                except ValueError:
                                    continue
                                if "football/nfl" in sport_path:
                                    if grp_name == "passing" and lbl == "YDS":
                                        p_dict["passing_yards"] = num
                                    elif grp_name == "rushing" and lbl == "YDS":
                                        p_dict["rushing_yards"] = num
                                    elif grp_name == "rushing" and lbl == "TD":
                                        p_dict["anytime_td"] = p_dict.get("anytime_td", 0.0) + num
                                    elif grp_name == "receiving" and lbl == "YDS":
                                        p_dict["receiving_yards"] = num
                                    elif grp_name == "receiving" and lbl == "REC":
                                        p_dict["receptions"] = num
                                    elif grp_name == "receiving" and lbl == "TD":
                                        p_dict["anytime_td"] = p_dict.get("anytime_td", 0.0) + num
                                else:
                                    if lbl == "PTS":
                                        p_dict["PTS"] = num
                                    elif lbl == "REB":
                                        p_dict["REB"] = num
                                    elif lbl == "AST":
                                        p_dict["AST"] = num
                                    elif lbl == "3PM":
                                        p_dict["FG3M"] = num
                            if "football/nfl" in sport_path:
                                p_dict["rush_rec_yards"] = (
                                    p_dict.get("rushing_yards", 0.0)
                                    + p_dict.get("receiving_yards", 0.0)
                                )
                            if "basketball/nba" in sport_path and all(
                                k in p_dict for k in ["PTS", "REB", "AST"]
                            ):
                                p_dict["PRA"] = p_dict["PTS"] + p_dict["REB"] + p_dict["AST"]
    except Exception:
        pass
    return winners, player_stats


def auto_grade_pending_picks():
    df = load_tracked_picks()
    if df.empty or "Pending" not in df["Status"].values:
        return df, 0

    graded_count = 0
    sport_urls = {
        "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
        "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
        "Men's CBB": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard?groups=50&limit=200",
        "College Football": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?groups=80&limit=100",
    }

    cache = {}
    for idx, row in df.iterrows():
        if row["Status"] != "Pending":
            continue
        sp = str(row["Sport"])
        dt_str = str(row["Date"]).replace("-", "")
        if sp not in sport_urls:
            continue
        if (sp, dt_str) not in cache:
            cache[(sp, dt_str)] = _fetch_espn_boxscore_stats(sport_urls[sp], dt_str)

        win_teams, p_boxes = cache[(sp, dt_str)]
        cat = str(row["Category"])
        sel = str(row["Selection"])

        if "Winner" in cat and win_teams:
            picked = sel.replace(" TO WIN", "").strip().upper()
            if picked in win_teams:
                df.at[idx, "Status"] = "WON ✅"
                df.at[idx, "Actual_Result"] = f"{picked} Won"
            else:
                df.at[idx, "Status"] = "LOST ❌"
                df.at[idx, "Actual_Result"] = f"{picked} Lost"
            graded_count += 1

        elif "ANYTIME TD" in sel.upper() and p_boxes:
            p_raw = sel.upper().replace("ANYTIME TD", "").strip()
            p_norm = pro_sim._norm_name(p_raw)
            if p_norm in p_boxes:
                tds = p_boxes[p_norm].get("anytime_td", 0.0)
                df.at[idx, "Actual_Result"] = f"{int(tds)} TD(s)"
                df.at[idx, "Status"] = "WON ✅" if tds >= 1.0 else "LOST ❌"
                graded_count += 1

        elif "OVER " in sel.upper() and p_boxes:
            m = re.match(r"^(.*?)\s+OVER\s+([\d\.]+)\s+(\S+)$", sel.strip(), re.IGNORECASE)
            if m:
                p_norm = pro_sim._norm_name(m.group(1))
                line_val = float(m.group(2))
                stat_key = m.group(3)
                if p_norm in p_boxes:
                    actual_val = None
                    for k, v in p_boxes[p_norm].items():
                        if k.lower() == stat_key.lower():
                            actual_val = v
                            break
                    if actual_val is not None:
                        df.at[idx, "Actual_Result"] = f"{actual_val:.1f} {stat_key}"
                        df.at[idx, "Status"] = "WON ✅" if actual_val > line_val else "LOST ❌"
                        graded_count += 1

    if graded_count > 0:
        df.to_csv(PICKS_LOG_FILE, index=False)
    return df, graded_count


def _prob_to_ml(prob):
    p = float(np.clip(prob, 0.01, 0.99))
    if p >= 0.50:
        return f"{int(round(-100.0 * p / (1.0 - p)))}"
    return f"+{int(round(100.0 * (1.0 - p) / p))}"


def calc_ev_and_kelly(true_prob, book_odds_input, bankroll=1000.0):
    if hasattr(pro_sim, "compute_ev_and_kelly"):
        return pro_sim.compute_ev_and_kelly(true_prob, book_odds_input, bankroll)
    try:
        val = float(str(book_odds_input).replace("x", "").strip())
    except ValueError:
        val = -110.0
    if 1.01 <= val <= 50.0:
        dec_odds = val
    elif val >= 100.0:
        dec_odds = 1.0 + (val / 100.0)
    elif val <= -100.0:
        dec_odds = 1.0 + (100.0 / abs(val))
    else:
        dec_odds = 1.91
    implied_prob = 1.0 / dec_odds
    ev_pct = (true_prob * dec_odds) - 1.0
    edge_pct = true_prob - implied_prob
    b = dec_odds - 1.0
    full_kelly = max(0.0, ((b * true_prob) - (1.0 - true_prob)) / max(b, 0.01))
    quarter_kelly_pct = full_kelly * 0.25
    return {
        "dec_odds": round(dec_odds, 2),
        "implied_prob": implied_prob,
        "edge_pct": edge_pct,
        "ev_pct": ev_pct,
        "kelly_pct": quarter_kelly_pct,
        "rec_stake": round(bankroll * quarter_kelly_pct, 2),
    }


def resolve_nfl_primetime_filter(matchup_map, scope_choice, widget_key):
    all_games = sorted({info["game_label"] for info in matchup_map.values()})
    if "Full Week" in scope_choice:
        return False, None

    if "Thursday" in scope_choice:
        tnf_g = sorted({
            info["game_label"] for info in matchup_map.values() if info.get("is_thursday")
        })
        if len(tnf_g) == 1:
            st.info(f"**Thursday Night Football (TNF):** {tnf_g[0]}")
            return True, tnf_g[0]
        if len(tnf_g) > 1:
            pick = st.selectbox("Select TNF Game:", tnf_g, key=widget_key)
            return True, pick
        st.warning("No Thursday Night Football game flagged — select a standalone game below:")

    elif "Sunday Night" in scope_choice:
        snf_g = sorted({
            info["game_label"] for info in matchup_map.values() if info.get("is_sunday_night")
        })
        if len(snf_g) == 1:
            st.info(f"**Sunday Night Football (SNF):** {snf_g[0]}")
            return True, snf_g[0]
        if len(snf_g) > 1:
            pick = st.selectbox("Select SNF Game:", snf_g, key=widget_key)
            return True, pick
        st.warning("No Sunday Night Football game flagged — select a standalone game below:")

    elif "Monday Night" in scope_choice:
        mnf_g = sorted({
            info["game_label"] for info in matchup_map.values() if info.get("is_monday_night")
        })
        if len(mnf_g) == 1:
            st.info(f"**Monday Night Football (MNF):** {mnf_g[0]}")
            return True, mnf_g[0]
        if len(mnf_g) > 1:
            pick = st.selectbox("Select MNF Game (Doubleheader):", mnf_g, key=widget_key)
            return True, pick
        st.warning("No Monday Night Football game flagged — select a standalone game below:")

    if all_games:
        pick = st.selectbox("Select Single Game for SGP:", all_games, key=widget_key)
        return True, pick
    return True, None


def run_nfl_game_winners(ctx):
    if hasattr(pro_sim, "simulate_nfl_games"):
        return pro_sim.simulate_nfl_games(ctx)
    return []


def run_nba_game_winners(ctx):
    if hasattr(pro_sim, "simulate_nba_games"):
        return pro_sim.simulate_nba_games(ctx)
    return []


def ensure_nfl_derived_cols(df):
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


def ensure_nba_dk_pts(df):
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

    dd = (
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
        + np.where(dd >= 2, 1.5, 0.0)
        + np.where(dd >= 3, 3.0, 0.0)
    )
    return df


def render_scout_box(text):
    if text:
        html_str = (
            f"<div class='scout-box'>🧠 <b>Why the Model Thinks This:</b> {text}</div>"
        )
        st.markdown(html_str, unsafe_allow_html=True)


def render_tiered_game_winners(games_list, max_tiers=6, sport_label="NFL"):
    if not games_list:
        st.warning(f"No {sport_label} matchups matched your filter.")
        return

    top_games = games_list[:max_tiers]
    tier_headers = [
        "🥇 TIER 1 — HIGHEST-CONFIDENCE STRAIGHT-UP WINNER",
        "🥈 TIER 2 — PRIME SITUATIONAL / EFFICIENCY FAVORITE",
        "🥉 TIER 3 — SOLID MONEYLINE LEAN",
    ]

    st.markdown(f"### 🏆 Tiered {sport_label} Game Winner Projections (Top {len(top_games)})")

    for idx, g in enumerate(top_games, start=1):
        t_lbl = tier_headers[idx - 1] if idx <= 3 else f"🎯 TIER {idx} — MATCHUP LEAN"
        cap_txt = f"**{t_lbl}** • {g['Matchup']}"
        with st.container(border=True):
            st.caption(cap_txt)
            c1, c2, c3, c4, c5 = st.columns([2.1, 1, 1, 1.3, 0.8])
            c1.markdown(f"#### #{idx} {g['Projected Winner']} TO WIN")
            c2.metric("Win Prob", f"{g['Win Prob']:.1%}", f"Fair ML: {g['Fair Moneyline']}")
            c3.metric("Fair Payout", g["Fair Payout"], f"Home: {g['Home Win %']}")
            c4.metric("Proj Score", g["Proj Score"], f"Away: {g['Away Win %']}")
            if c5.button("📌 Track", key=f"trk_gw_{sport_label}_{idx}"):
                save_tracked_pick(
                    sport_label,
                    "Game Winner",
                    f"{g['Projected Winner']} TO WIN",
                    g["Matchup"],
                    g["Win Prob"],
                    g["Fair Moneyline"],
                )
                st.toast(f"Saved {g['Projected Winner']} to Pick Tracker!")
            why_gw = (
                f"{g['Projected Winner']} holds a {g['Win Prob']:.1%} simulated win edge "
                f"({g['Proj Score']}) factoring in home-field advantage, rest/fatigue, and {g['Flags']}."
            )
            render_scout_box(why_gw)

    with st.expander(f"📋 View Full {sport_label} Slate Moneyline Board"):
        df_g = pd.DataFrame(games_list).copy()
        df_g["Win Prob"] = df_g["Win Prob"].map(lambda x: f"{x:.1%}")
        cols = [
            "Matchup", "Projected Winner", "Win Prob",
            "Fair Moneyline", "Fair Payout", "Proj Score", "Flags",
        ]
        st.dataframe(df_g[cols], use_container_width=True, hide_index=True)


def render_parlay_tickets(legs, n_legs, max_parlays, is_single_game=False, sport_label="NFL"):
    best_per_player = []
    seen_p = set()
    for lg in sorted(legs, key=lambda x: x["over_prob"], reverse=True):
        if lg["player"] not in seen_p:
            seen_p.add(lg["player"])
            best_per_player.append(lg)

    if len(best_per_player) < n_legs:
        st.warning(
            f"Found {len(best_per_player)} distinct player leg(s), fewer than {n_legs} needed. "
            "Try selecting more games or lowering Min Hit Rate % / Line Aggressiveness."
        )
        return

    candidate_pool = best_per_player[:22]
    scored_combos = []

    for combo in itertools.combinations(candidate_pool, n_legs):
        if is_single_game and len({x["game"] for x in combo}) > 1:
            continue

        raw_prob = float(np.prod([x["over_prob"] for x in combo]))
        corr_boost = 1.0
        is_correlated = False

        if sport_label == "NFL":
            qb_legs = [
                x for x in combo
                if x.get("position") == "QB" and x["stat"] == "passing_yards"
            ]
            for qb_leg in qb_legs:
                has_stack = any(
                    x["team"] == qb_leg["team"]
                    and x.get("position") in ["WR", "TE"]
                    and x["stat"] in ["receiving_yards", "receptions", "rush_rec_yards"]
                    for x in combo
                )
                if has_stack:
                    corr_boost = 1.06
                    is_correlated = True
                    break

        adj_prob = min(0.95, raw_prob * corr_boost)
        avg_cons = float(np.mean([x["consistency"] for x in combo]))
        rank_score = adj_prob * (0.85 + 0.15 * avg_cons)
        scored_combos.append((rank_score, adj_prob, is_correlated, combo))

    scored_combos.sort(key=lambda item: item[0], reverse=True)

    selected_tickets = []
    player_usage = {}
    max_reuse = 2 if is_single_game else 1

    for rank_score, adj_prob, is_corr, combo in scored_combos:
        if any(player_usage.get(x["player"], 0) >= max_reuse for x in combo):
            continue
        for x in combo:
            player_usage[x["player"]] = player_usage.get(x["player"], 0) + 1
        selected_tickets.append((adj_prob, is_corr, combo))
        if len(selected_tickets) >= max_parlays:
            break

    if len(selected_tickets) < max_parlays:
        used_sigs = {tuple(sorted(x["player"] for x in t[2])) for t in selected_tickets}
        for rank_score, adj_prob, is_corr, combo in scored_combos:
            sig = tuple(sorted(x["player"] for x in combo))
            if sig in used_sigs:
                continue
            used_sigs.add(sig)
            selected_tickets.append((adj_prob, is_corr, combo))
            if len(selected_tickets) >= max_parlays:
                break

    if not selected_tickets:
        st.warning("Could not form valid parlays. Try reducing Legs per Parlay.")
        return

    tier_labels = [
        "🥇 TIER 1 — TOP ANCHOR PARLAY (Highest Hit Probability)",
        "🥈 TIER 2 — PRIME CORRELATED / VALUE PARLAY",
        "🥉 TIER 3 — DIVERSIFIED SECONDARY PARLAY",
    ]

    st.markdown(f"### 🎟️ Tiered {n_legs}-Leg Parlays ({len(selected_tickets)} Tickets)")

    for idx, (comb_prob, is_corr, combo) in enumerate(selected_tickets, start=1):
        fair_payout = round(1.0 / max(comb_prob, 0.01), 2)
        n_g = len({x["game"] for x in combo})
        matchup_title = combo[0]["game"] if n_g == 1 else f"{n_g}-Game Slate"
        t_lbl = tier_labels[idx - 1] if idx <= 3 else f"🎯 TIER {idx} — ALTERNATE COMBO"
        stack_badge = " • 🔗 QB+Receiver Correlated" if is_corr else ""
        cap_txt = f"**{t_lbl}**{stack_badge}"

        with st.container(border=True):
            st.caption(cap_txt)
            h1, h2, h3, h4 = st.columns([2.1, 1, 1, 0.8])
            h1.markdown(f"#### 🎫 Ticket #{idx} — {matchup_title}")
            h2.metric("Combined Hit Prob", f"{comb_prob:.1%}")
            h3.metric("Fair Payout", f"{fair_payout:.2f}x")
            if h4.button("📌 Track", key=f"trk_par_{sport_label}_{idx}"):
                legs_txt = " + ".join([f"{x['player']} O{x['line']} {x['stat']}" for x in combo])
                save_tracked_pick(
                    sport_label,
                    f"{n_legs}-Leg Parlay",
                    legs_txt,
                    matchup_title,
                    comb_prob,
                    f"{fair_payout:.2f}x",
                )
                st.toast(f"Saved Ticket #{idx} to Pick Tracker!")

            ticket_rows = []
            for leg_i, lg in enumerate(combo, start=1):
                ticket_rows.append({
                    "Leg": f"Leg {leg_i}",
                    "Player": lg["player"],
                    "Pos": lg.get("position", "-"),
                    "Team": lg["team"],
                    "Matchup": lg["game"],
                    "Pick": f"OVER {lg['line']} {lg['stat'].upper()}",
                    "Proj": round(lg["proj"], 1),
                    "Hit Prob": f"{lg['over_prob']:.1%}",
                    "Why This Leg": lg.get("why_text", lg["flags"]),
                })
            st.dataframe(pd.DataFrame(ticket_rows), use_container_width=True, hide_index=True)


def render_tiered_value_plays(candidates, max_tiers=6, sport_label="NFL"):
    if not candidates:
        st.warning(
            f"No {sport_label} props matched that 2x–3x window. "
            "Try widening the Min/Max Hit Rate sliders."
        )
        return

    sorted_cands = sorted(candidates, key=lambda x: x["value_score"], reverse=True)
    unique_plays = []
    seen_players = set()
    for item in sorted_cands:
        if item["Player"] not in seen_players:
            seen_players.add(item["Player"])
            unique_plays.append(item)

    top_plays = unique_plays[:max_tiers]
    tier_headers = [
        "🥇 TIER 1 — TOP 2x–3x ANCHOR VALUE PLAY",
        "🥈 TIER 2 — PRIME MATCHUP & FORM EDGE",
        "🥉 TIER 3 — HIGH-UPSIDE VALUE PLAY",
    ]

    st.markdown(f"### 💎 Tiered {sport_label} 2x–3x Multiplier Plays (Top {len(top_plays)})")

    for idx, play in enumerate(top_plays, start=1):
        t_lbl = tier_headers[idx - 1] if idx <= 3 else f"🎯 TIER {idx} — SECONDARY VALUE"
        cap_txt = f"**{t_lbl}** • Matchup: {play['Matchup']}"
        with st.container(border=True):
            st.caption(cap_txt)
            c1, c2, c3, c4, c5 = st.columns([2.1, 1, 1, 1, 0.8])
            p_head = (
                f"#### #{idx} {play['Player']} ({play['Team']}) — "
                f"OVER {play['Alt Line']} {play['Stat'].upper()}"
            )
            c1.markdown(p_head)
            c2.metric("Sim Hit Prob", play["Sim Prob"], f"Proj: {play['Median Proj']}")
            c3.metric("Fair Payout", play["Fair Payout"], f"100g: {play['Last 100g (Weighted)']}")
            c4.metric("500g Weighted", play["Last 500g (Weighted)"], f"Form: {play['Form Trend']}")
            if c5.button("📌 Track", key=f"trk_val_{sport_label}_{idx}"):
                save_tracked_pick(
                    sport_label,
                    "2x-3x Alt Prop",
                    f"{play['Player']} OVER {play['Alt Line']} {play['Stat']}",
                    play["Matchup"],
                    play["raw_prob"],
                    play["Fair Payout"],
                )
                st.toast(f"Saved {play['Player']} to Pick Tracker!")
            render_scout_box(play.get("why_text", play["Flags"]))

    with st.expander("📋 View All Qualifying 2x–3x Value Candidates (Full Table)"):
        disp_cols = [
            "Player", "Team", "Matchup", "Stat", "Alt Line", "Median Proj",
            "Sim Prob", "Fair Payout", "Last 100g (Weighted)", "Last 500g (Weighted)", "Flags",
        ]
        st.dataframe(pd.DataFrame(unique_plays)[disp_cols], use_container_width=True, hide_index=True)


def render_tiered_attd_plays(candidates, max_tiers=6):
    if not candidates:
        st.warning("No Anytime TD scorers matched your minimum probability threshold.")
        return

    sorted_cands = sorted(candidates, key=lambda x: x["rank_score"], reverse=True)
    top_plays = sorted_cands[:max_tiers]
    tier_headers = [
        "🥇 TIER 1 — TOP ANCHOR ANYTIME TD SCORER",
        "🥈 TIER 2 — PRIME RED-ZONE & MATCHUP TD PLAY",
        "🥉 TIER 3 — HIGH-UPSIDE / PLUS-MONEY TD VALUE",
    ]

    st.markdown(f"### 🏈 Tiered Anytime Touchdown Scorers (Top {len(top_plays)})")

    for idx, play in enumerate(top_plays, start=1):
        t_lbl = tier_headers[idx - 1] if idx <= 3 else f"🎯 TIER {idx} — SECONDARY ATTD PLAY"
        cap_txt = f"**{t_lbl}** • Matchup: {play['Matchup']}"
        with st.container(border=True):
            st.caption(cap_txt)
            c1, c2, c3, c4, c5 = st.columns([2.1, 1, 1, 1, 0.8])
            p_head = f"#### #{idx} {play['Player']} ({play['Pos']} — {play['Team']}) — ANYTIME TD"
            c1.markdown(p_head)
            c2.metric("Sim ATTD Prob", play["Sim Prob"], f"Exp TDs: {play['Exp TDs']}")
            c3.metric("Fair Payout", play["Fair Payout"], f"100g: {play['Last 100g (Weighted)']}")
            c4.metric("500g Weighted", play["Last 500g (Weighted)"], f"Def Trend: {play['Def Trend']}")
            if c5.button("📌 Track", key=f"trk_td_{idx}"):
                save_tracked_pick(
                    "NFL",
                    "Anytime TD",
                    f"{play['Player']} ANYTIME TD",
                    play["Matchup"],
                    play["raw_prob"],
                    play["Fair Payout"],
                )
                st.toast(f"Saved {play['Player']} ATTD to Pick Tracker!")
            render_scout_box(play.get("why_text", play["Flags"]))

    with st.expander("📋 View All Qualifying Anytime TD Scorers (Full Table)"):
        disp_cols = [
            "Player", "Pos", "Team", "Matchup", "Exp TDs",
            "Sim Prob", "Fair Payout", "Last 100g (Weighted)", "Last 500g (Weighted)", "Flags",
        ]
        st.dataframe(pd.DataFrame(sorted_cands)[disp_cols], use_container_width=True, hide_index=True)


@st.cache_resource(show_spinner="Loading NFL 2-year stats, live stadium weather, rosters & IR...")
def get_nfl():
    ctx = pro_sim.build_nfl_context()
    ctx["reg_stats"] = ensure_nfl_derived_cols(ctx["reg_stats"])
    return ctx


@st.cache_resource(show_spinner="Loading NBA 2-year stats & live slate...")
def get_nba(date_str):
    ctx = pro_sim.build_nba_context(date_str)
    ctx["nba_df"] = ensure_nba_dk_pts(ctx["nba_df"])
    return ctx


@st.cache_resource(show_spinner="Loading Men's CBB 2-year SOS-adjusted stats & D1 slate...")
def get_ncaab(date_str):
    return col_sim.build_ncaab_context(date_str)


@st.cache_resource(show_spinner="Loading College Football 2-year stats & FBS matchups...")
def get_ncaaf():
    return col_sim.build_ncaaf_context()


# =====================================================================
#                   TOP COMMAND-CENTER HEADER & KPIS
# =====================================================================
st.title("📊 1,000,000-Sim Multi-Sport Command Center")
st.caption(
    "NFL • NBA • Men's CBB • CFB | Play-by-Play Sim Visualizer • Rush+Rec Scrimmage • "
    "Live Kickoff Weather • AI Scout Breakdowns • Auto-Grading Pick Tracker"
)

df_picks_top = load_tracked_picks()
won_top = int((df_picks_top["Status"] == "WON ✅").sum()) if not df_picks_top.empty else 0
lost_top = int((df_picks_top["Status"] == "LOST ❌").sum()) if not df_picks_top.empty else 0
pend_top = int((df_picks_top["Status"] == "Pending").sum()) if not df_picks_top.empty else 0
wr_top = f"{(won_top / (won_top + lost_top)):.1%}" if (won_top + lost_top) > 0 else "—"

sport_tab = st.sidebar.radio(
    "Navigation",
    [
        "🏈 NFL",
        "🏀 NBA",
        "🎓 Men's College Basketball",
        "🏟️ College Football",
        "🔗 Cross-Sport Ticket Builder & +EV Lab",
        f"📒 Pick Tracker & Auto-Grader ({pend_top} Pending)",
    ],
)

with st.sidebar.expander("⚙️ Bankroll & Live Odds API", expanded=True):
    user_bankroll = st.number_input("Bankroll ($)", min_value=50.0, value=1000.0, step=50.0)
    odds_api_key = st.text_input("The Odds API Key (Optional)", type="password")
    st.metric("Tracked Record", f"{won_top}W - {lost_top}L", f"Win Rate: {wr_top}")

if "custom_ticket" not in st.session_state:
    st.session_state["custom_ticket"] = []

PRIMETIME_OPTIONS = [
    "🏈 Full Week Slate",
    "🌙 Thursday Night Football (TNF)",
    "🌃 Sunday Night Football (SNF)",
    "⚡ Monday Night Football (MNF)",
    "🎯 Custom Single Game (SGP)",
]

# =====================================================================
#                             NFL WEB TAB
# =====================================================================
if sport_tab == "🏈 NFL":
    ctx = get_nfl()
    ctx["reg_stats"] = ensure_nfl_derived_cols(ctx["reg_stats"])
    reg_stats = ctx["reg_stats"]
    team_col = ctx["team_col"]
    matchup_map = ctx["matchup_map"]

    wx_rows = pro_sim.get_nfl_weather_report(ctx) if hasattr(pro_sim, "get_nfl_weather_report") else []
    bad_wx_games = [r for r in wx_rows if r.get("Bad Weather")]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("NFL Season / Week", f"{ctx['season']} • Wk {ctx['week']}", f"{len(matchup_map) // 2} Matchups")
    k2.metric("Severe Weather Games", f"{len(bad_wx_games)} Alert(s)", "Open-Meteo Kickoff GPS")
    k3.metric("Active Roster Filter", f"{len(ctx['out_players'])} Out/IR", "Live ESPN Sync")
    k4.metric("Tracked Record", f"{won_top}W - {lost_top}L", f"{pend_top} Pending")

    if bad_wx_games:
        bad_summary = "  |  ".join([f"**{r['Matchup']}**: {r['Forecast']}" for r in bad_wx_games])
        st.warning(f"🌦️ **Severe Kickoff Weather Alerts:** {bad_summary}")

    mode = st.tabs([
        "🌦️ Stadium Weather",
        "🏆 Game Winners",
        "🎬 Play-by-Play Sim",
        "🔍 Single Prop + Why",
        "🎰 Custom Multi-Game Parlay Builder",
        "💎 2x–3x Value Finder",
        "🏈 Anytime TD Finder",
        "⚡ DFS & Showdown CPT",
    ])

    with mode[0]:
        st.markdown("### 🌦️ Live NFL Stadium Kickoff Weather & Prop Impact Board")
        st.caption("Powered by Open-Meteo hourly GPS forecasts at exact stadium coordinates & kickoff times.")
        if wx_rows:
            df_wx = pd.DataFrame(wx_rows).drop(columns=["Bad Weather"])
            st.dataframe(df_wx, use_container_width=True, hide_index=True)
        else:
            st.info("No Week games loaded for weather check.")

    with mode[1]:
        st.markdown("### 🏆 NFL Straight-Up Game Winner Projections (Weather & Injury Adjusted)")
        c1, c2, c3 = st.columns(3)
        nfl_min_wp = c1.slider("Min Win Probability %", 50, 85, 52, key="nfl_gw_min") / 100.0
        nfl_gw_tiers = c2.slider("Tiered Games to Show", 2, 16, 6, key="nfl_gw_tiers")
        nfl_gw_filter = c3.selectbox(
            "Slate / Primetime Filter",
            [
                "🏈 Full Week Slate",
                "🌙 Thursday Night Football (TNF)",
                "🌃 Sunday Night Football (SNF)",
                "⚡ Monday Night Football (MNF)",
                "🌟 All Primetime Games (TNF + SNF + MNF)",
            ],
            key="nfl_gw_filt",
        )

        if st.button("🚀 Simulate Week's NFL Game Winners", key="run_nfl_gw", type="primary"):
            g_res = run_nfl_game_winners(ctx)
            if "Thursday" in nfl_gw_filter:
                g_res = [g for g in g_res if g.get("Is TNF")]
            elif "Sunday Night" in nfl_gw_filter:
                g_res = [g for g in g_res if g.get("Is SNF")]
            elif "Monday Night" in nfl_gw_filter:
                g_res = [g for g in g_res if g.get("Is MNF")]
            elif "All Primetime" in nfl_gw_filter:
                g_res = [g for g in g_res if g.get("Is TNF") or g.get("Is SNF") or g.get("Is MNF")]

            g_res = [g for g in g_res if g["Win Prob"] >= nfl_min_wp]
            render_tiered_game_winners(g_res, max_tiers=nfl_gw_tiers, sport_label="NFL")

    with mode[2]:
        st.markdown("### 🎬 Simulated NFL Drive-by-Drive & Win-Probability Visualizer")
        all_g_viz = sorted({info["game_label"] for info in matchup_map.values()})
        vc1, vc2 = st.columns([2.5, 1])
        viz_game = vc1.selectbox("Select NFL Matchup to Simulate", all_g_viz, key="nfl_viz_g")
        if "nfl_viz_seed" not in st.session_state:
            st.session_state["nfl_viz_seed"] = 42
        if vc2.button("🎲 Simulate New Game Script", key="nfl_viz_btn", type="primary"):
            st.session_state["nfl_viz_seed"] += 1

        if viz_game:
            sim_out = g_viz.simulate_nfl_drive_by_drive(
                ctx, viz_game, seed=st.session_state["nfl_viz_seed"]
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Simulated Final",
                f"{sim_out['away']} {sim_out['away_score']} — {sim_out['home']} {sim_out['home_score']}",
            )
            m2.metric("Simulated Winner", f"🏆 {sim_out['winner']}")
            m3.metric("Kickoff Weather", sim_out["weather"])
            m4.metric("Total Drives", len(sim_out["drives_df"]))

            ch1, ch2 = st.columns(2)
            with ch1:
                st.caption("**Live Win Probability Trajectory (%)**")
                wp_cols = [f"{sim_out['home']} Win %", f"{sim_out['away']} Win %"]
                st.line_chart(sim_out["timeline_df"].set_index("Drive")[wp_cols])
            with ch2:
                st.caption("**Running Score Trajectory**")
                sc_cols = [f"{sim_out['home']} Score", f"{sim_out['away']} Score"]
                st.line_chart(sim_out["timeline_df"].set_index("Drive")[sc_cols])

            st.markdown("#### 📋 Drive-by-Drive Play Log")
            st.dataframe(sim_out["drives_df"], use_container_width=True, hide_index=True)

            st.markdown("#### 📊 Simulated Box-Score Leaders")
            st.dataframe(sim_out["box_df"], use_container_width=True, hide_index=True)

    with mode[3]:
        col1, col2, col3, col4, col5 = st.columns([1.5, 1.4, 1, 1, 1])
        player_in = col1.text_input("Player Name", value="Josh Allen")
        stat_in = col2.selectbox(
            "Stat",
            [
                "passing_yards", "rushing_yards", "receiving_yards", "rush_rec_yards",
                "receptions", "anytime_td", "dk_points",
                "passing_tds", "rushing_tds", "receiving_tds",
            ],
        )
        default_line = (
            0.5 if stat_in == "anytime_td"
            else (85.5 if stat_in == "rush_rec_yards" else 245.5)
        )
        line_in = col3.number_input("Sportsbook Line", value=default_line, step=0.5)
        book_odds_in = col4.text_input("Book Odds / Mult", value="-115")
        star_out = col5.checkbox("Teammate OUT (+8%)")

        if st.button("Run 1,000,000 Simulations + Scout Breakdown", key="nfl_single", type="primary"):
            p_logs = reg_stats[
                reg_stats["player_display_name"].str.contains(player_in, case=False, na=False)
            ]
            if p_logs.empty:
                st.error(f"No NFL player found matching '{player_in}'.")
            else:
                p_team = p_logs.sort_values("sort_key")[team_col].iloc[-1]
                opp = matchup_map[p_team]["opponent"] if p_team in matchup_map else ""
                bump = 1.08 if star_out else 1.0
                res = pro_sim.simulate_nfl_prop(ctx, p_logs, opp, stat_in, line_in, manual_bump=bump)
                ev_info = calc_ev_and_kelly(res["over_prob"], book_odds_in, user_bankroll)

                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric(
                        "Median / Exp Proj",
                        f"{res['proj']:.2f}",
                        f"Floor {res['floor']:.1f} / Ceil {res['ceiling']:.1f}",
                    )
                    c2.metric(
                        f"OVER {line_in} Prob",
                        f"{res['over_prob']:.1%}",
                        f"Fair: {res['fair_mult']:.2f}x",
                    )
                    c3.metric(
                        "Expected Value (+EV)",
                        f"{ev_info['ev_pct']:+.1%}",
                        f"Edge: {ev_info['edge_pct']:+.1%}",
                    )
                    c4.metric(
                        "Quarter-Kelly Stake",
                        f"${ev_info['rec_stake']:.2f}",
                        f"Consistency: {res['consistency']:.0%}",
                    )

                    render_scout_box(res.get("why_text", ""))
                    st.caption(f"**Matchup:** {res['game']} | **Environment:** {res['script_note']}")

                    b1, b2 = st.columns(2)
                    if b1.button("➕ Add Leg to Cross-Sport Ticket Builder", key="add_nfl_leg"):
                        st.session_state["custom_ticket"].append({
                            "sport": "NFL",
                            "player": res["player"],
                            "team": res["team"],
                            "position": res["position"],
                            "game": res["game"],
                            "stat": stat_in,
                            "line": line_in,
                            "over_prob": res["over_prob"],
                        })
                        st.toast(f"Added {res['player']} to Custom Ticket!")
                    if b2.button("📌 Save to Pick Tracker (Auto-Grades Box Score)", key="save_nfl_single"):
                        sel_txt = (
                            f"{res['player']} ANYTIME TD"
                            if stat_in == "anytime_td"
                            else f"{res['player']} OVER {line_in} {stat_in}"
                        )
                        save_tracked_pick(
                            "NFL", "Single Prop", sel_txt,
                            res["game"], res["over_prob"], book_odds_in,
                            ev_info["ev_pct"], ev_info["rec_stake"],
                        )
                        st.toast("Saved pick to Tracker!")

    with mode[4]:
        st.markdown("### 🎰 Personalized NFL Multi-Game Parlay & SGP Builder")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        min_hr = c1.slider("Min Hit Rate %", 55, 95, 72, key="nfl_hr") / 100.0
        n_legs = c2.selectbox("Legs / Parlay", [2, 3, 4, 5], index=1, key="nfl_nlegs")
        max_tickets = c3.slider("Tickets to Show", 1, 8, 4, key="nfl_max_tix")
        disc = c4.slider("Aggressiveness", 0.70, 1.05, 0.85, 0.05, key="nfl_disc")
        skip_bo = c5.checkbox("Skip Blowouts", value=False, key="nfl_bo1")
        skip_bad_wx_pass = c6.checkbox("Skip Bad-Wx Pass", value=True, key="nfl_wx_f1")

        all_nfl_games = sorted({info["game_label"] for info in matchup_map.values()})
        g_col1, g_col2 = st.columns([1.2, 3])
        nfl_all_games_chk = g_col1.checkbox("Select All Games", value=True, key="nfl_par_all_chk")
        nfl_pt_preset = g_col2.radio(
            "Quick Primetime Filter",
            ["Custom / All Selected", "🌙 TNF Only", "🌃 SNF Only", "⚡ MNF Only"],
            horizontal=True,
            key="nfl_par_pt_quick",
        )

        if "TNF Only" in nfl_pt_preset:
            default_nfl_games = sorted({
                info["game_label"] for info in matchup_map.values() if info.get("is_thursday")
            })
        elif "SNF Only" in nfl_pt_preset:
            default_nfl_games = sorted({
                info["game_label"] for info in matchup_map.values() if info.get("is_sunday_night")
            })
        elif "MNF Only" in nfl_pt_preset:
            default_nfl_games = sorted({
                info["game_label"] for info in matchup_map.values() if info.get("is_monday_night")
            })
        else:
            default_nfl_games = all_nfl_games if nfl_all_games_chk else all_nfl_games[:2]

        selected_nfl_games = st.multiselect(
            "Choose Matchups to Include in Parlay Pool (Pick 1 for SGP, multiple games, or All Games):",
            options=all_nfl_games,
            default=default_nfl_games,
            key="nfl_par_multi_games",
        )

        if st.button("🚀 Build Personalized NFL Parlays", key="nfl_parlay", type="primary"):
            if not selected_nfl_games:
                st.warning("Please select at least one NFL game above.")
            else:
                recent_pool = reg_stats[
                    (reg_stats["season"] == ctx["season"])
                    & (reg_stats["week"] >= max(1, ctx["week"] - 4))
                ]
                active = recent_pool[
                    ["player_id", "player_display_name", "position", team_col]
                ].drop_duplicates(subset=["player_id"])
                vol_map = {
                    "passing_yards": ("attempts", 8),
                    "rushing_yards": ("carries", 4),
                    "receiving_yards": ("targets", 2),
                    "rush_rec_yards": ("touches", 6),
                    "receptions": ("targets", 2),
                }
                pos_props = {
                    "QB": ["passing_yards", "rushing_yards"],
                    "RB": ["rushing_yards", "receiving_yards", "rush_rec_yards"],
                    "WR": ["receiving_yards", "receptions"],
                    "TE": ["receiving_yards", "receptions"],
                }

                legs = []
                for _, p in active.iterrows():
                    p_norm = pro_sim._norm_name(p["player_display_name"])
                    if p_norm in ctx["out_players"]:
                        continue

                    if ctx.get("active_roster_team"):
                        if p_norm not in ctx["active_roster_team"]:
                            continue
                        t = ctx["active_roster_team"][p_norm]
                    else:
                        t = p[team_col]

                    pos = p["position"]
                    if t not in matchup_map or pos not in pos_props:
                        continue
                    if matchup_map[t]["game_label"] not in selected_nfl_games:
                        continue
                    if skip_bo and matchup_map[t]["blowout_prob"] >= 0.35:
                        continue

                    p_logs = reg_stats[reg_stats["player_id"] == p["player_id"]].sort_values("sort_key")
                    if len(p_logs) < 3:
                        continue

                    if pos == "QB":
                        recent_att = p_logs["attempts"].tail(4).mean() if "attempts" in p_logs.columns else 0
                        if recent_att < 20.0:
                            continue

                    for st_col in pos_props[pos]:
                        if skip_bad_wx_pass and matchup_map[t].get("is_bad_weather"):
                            if st_col in ["passing_yards", "receiving_yards", "receptions"]:
                                continue
                        v_col, m_vol = vol_map[st_col]
                        h = p_logs[p_logs[v_col] >= m_vol].tail(10)
                        if len(h) < 4:
                            continue
                        avg = h[st_col].mean()
                        if (st_col != "receptions" and avg < 16) or (st_col == "receptions" and avg < 3.0):
                            continue
                        res = pro_sim.simulate_nfl_prop(
                            ctx, p_logs, matchup_map[t]["opponent"], st_col,
                            np.floor(avg * disc) + 0.5, override_team=t,
                        )
                        if res["over_prob"] >= min_hr:
                            legs.append(res)

                legs.sort(key=lambda x: x["over_prob"], reverse=True)
                is_single = len(selected_nfl_games) == 1
                render_parlay_tickets(
                    legs, n_legs=n_legs, max_parlays=max_tickets,
                    is_single_game=is_single, sport_label="NFL",
                )

    with mode[5]:
        st.markdown("### 💎 Tiered NFL 2x–3x Multiplier Value Finder")
        c1, c2, c3, c4, c5 = st.columns(5)
        p_min = c1.slider("Min Hit Rate %", 20, 45, 30, key="nfl_v1") / 100.0
        p_max = c2.slider("Max Hit Rate %", 35, 60, 50, key="nfl_v2") / 100.0
        nfl_val_tiers = c3.slider("Tiered Plays", 2, 10, 6, key="nfl_v_tiers")
        val_scope = c4.selectbox("Primetime / Slate Filter", PRIMETIME_OPTIONS, key="nfl_val_scope")
        skip_bad_wx_v = c5.checkbox("Skip Bad-Wx Pass", value=True, key="nfl_wx_v")

        is_val_single, val_single_game = resolve_nfl_primetime_filter(
            matchup_map, val_scope, "nfl_val_game_pick"
        )

        if st.button("🚀 Find Tiered NFL 2x–3x Value Plays", key="nfl_val", type="primary"):
            recent_pool = reg_stats[
                (reg_stats["season"] == ctx["season"]) & (reg_stats["week"] >= max(1, ctx["week"] - 4))
            ]
            active = recent_pool[
                ["player_id", "player_display_name", "position", team_col]
            ].drop_duplicates(subset=["player_id"])
            vol_map = {
                "passing_yards": ("attempts", 10),
                "rushing_yards": ("carries", 5),
                "receiving_yards": ("targets", 3),
                "rush_rec_yards": ("touches", 7),
                "receptions": ("targets", 3),
            }
            pos_props = {
                "QB": ["passing_yards"],
                "RB": ["rushing_yards", "receiving_yards", "rush_rec_yards"],
                "WR": ["receiving_yards", "receptions"],
                "TE": ["receiving_yards", "receptions"],
            }

            rows = []
            for _, p in active.iterrows():
                p_norm = pro_sim._norm_name(p["player_display_name"])
                if p_norm in ctx["out_players"]:
                    continue
                t = (
                    ctx["active_roster_team"].get(p_norm, p[team_col])
                    if ctx.get("active_roster_team")
                    else p[team_col]
                )
                pos = p["position"]
                if t not in matchup_map or pos not in pos_props:
                    continue
                if is_val_single and val_single_game:
                    if matchup_map[t]["game_label"] != val_single_game:
                        continue
                p_logs = reg_stats[reg_stats["player_id"] == p["player_id"]].sort_values("sort_key")
                if len(p_logs) < 4:
                    continue
                if pos == "QB":
                    recent_att = p_logs["attempts"].tail(4).mean() if "attempts" in p_logs.columns else 0
                    if recent_att < 20.0:
                        continue
                for st_col in pos_props[pos]:
                    if skip_bad_wx_v and matchup_map[t].get("is_bad_weather"):
                        if st_col in ["passing_yards", "receiving_yards", "receptions"]:
                            continue
                    v_col, m_vol = vol_map[st_col]
                    h = p_logs[p_logs[v_col] >= m_vol].tail(10)
                    if len(h) < 4:
                        continue
                    rec_avg = h[st_col].tail(4).mean()
                    two_yr_avg = h[st_col].mean()
                    if (st_col != "receptions" and rec_avg < 20) or (st_col == "receptions" and rec_avg < 3.5):
                        continue
                    for mult in [1.15, 1.28]:
                        alt_line = np.floor(rec_avg * mult) + 0.5
                        res = pro_sim.simulate_nfl_prop(
                            ctx, p_logs, matchup_map[t]["opponent"], st_col, alt_line, override_team=t
                        )
                        if p_min <= res["over_prob"] <= p_max:
                            rep = pro_sim.generate_100_500_report(
                                reg_stats, ["season", "week"], st_col, alt_line,
                                reg_stats["player_display_name"] == res["player"],
                            )
                            form_ratio = rec_avg / max(two_yr_avg, 1.0)
                            edge_score = float(
                                res["over_prob"] * res["def_mult"] * res["script_mult"] * (0.9 + 0.1 * form_ratio)
                            )
                            rows.append({
                                "value_score": edge_score,
                                "raw_prob": res["over_prob"],
                                "why_text": res.get("why_text", ""),
                                "Player": res["player"],
                                "Team": res["team"],
                                "Matchup": res["game"],
                                "Stat": st_col,
                                "Alt Line": alt_line,
                                "Median Proj": round(res["proj"], 1),
                                "Sim Prob": f"{res['over_prob']:.1%}",
                                "Fair Payout": f"{res['fair_mult']:.2f}x",
                                "Form Trend": f"{form_ratio:.2f}x",
                                "Last 100g (Weighted)": f"{rep[100]['weighted_rate']:.1%}",
                                "Last 500g (Weighted)": f"{rep[500]['weighted_rate']:.1%}",
                                "Flags": res["flags"],
                            })
            render_tiered_value_plays(rows, max_tiers=nfl_val_tiers, sport_label="NFL")

    with mode[6]:
        st.markdown("### 🏈 Tiered NFL Anytime Touchdown Scorer Engine (TNF / SNF / MNF + Weather)")
        c1, c2, c3, c4 = st.columns(4)
        min_td_prob = c1.slider("Min Anytime TD %", 15, 70, 32, key="attd_min") / 100.0
        attd_tiers = c2.slider("Tiered TD Scorers", 2, 12, 6, key="attd_tiers")
        attd_scope = c3.selectbox("Primetime / Slate Filter", PRIMETIME_OPTIONS, key="attd_scope")
        include_qb_rush = c4.checkbox("Include Rushing QBs", value=True, key="attd_qb")

        is_attd_single, attd_single_game = resolve_nfl_primetime_filter(
            matchup_map, attd_scope, "attd_game_pick"
        )

        if st.button("🚀 Find Tiered Anytime TD Scorers", key="run_attd", type="primary"):
            recent_pool = reg_stats[
                (reg_stats["season"] == ctx["season"]) & (reg_stats["week"] >= max(1, ctx["week"] - 4))
            ]
            active = recent_pool[
                ["player_id", "player_display_name", "position", team_col]
            ].drop_duplicates(subset=["player_id"])
            allowed_pos = ["RB", "WR", "TE"] + (["QB"] if include_qb_rush else [])

            td_rows = []
            for _, p in active.iterrows():
                p_norm = pro_sim._norm_name(p["player_display_name"])
                if p_norm in ctx["out_players"]:
                    continue
                t = (
                    ctx["active_roster_team"].get(p_norm, p[team_col])
                    if ctx.get("active_roster_team")
                    else p[team_col]
                )
                pos = p["position"]
                if t not in matchup_map or pos not in allowed_pos:
                    continue
                if is_attd_single and attd_single_game:
                    if matchup_map[t]["game_label"] != attd_single_game:
                        continue

                p_logs = reg_stats[reg_stats["player_id"] == p["player_id"]].sort_values("sort_key")
                if len(p_logs) < 3:
                    continue

                if pos == "QB":
                    recent_att = p_logs["attempts"].tail(4).mean() if "attempts" in p_logs.columns else 0
                    recent_rush_td = (
                        p_logs["rushing_tds"].tail(6).mean() if "rushing_tds" in p_logs.columns else 0
                    )
                    if recent_att < 20.0 or recent_rush_td < 0.20:
                        continue
                else:
                    if p_logs["dk_points"].tail(6).mean() < 5.0:
                        continue

                res = pro_sim.simulate_nfl_prop(
                    ctx, p_logs, matchup_map[t]["opponent"], "anytime_td", 0.5, override_team=t
                )
                if res["over_prob"] >= min_td_prob:
                    rep = pro_sim.generate_100_500_report(
                        reg_stats, ["season", "week"], "anytime_td", 0.5,
                        reg_stats["player_display_name"] == res["player"],
                    )
                    rank_sc = float(res["over_prob"] * (0.85 + 0.15 * res["def_mult"]))
                    td_rows.append({
                        "rank_score": rank_sc,
                        "raw_prob": res["over_prob"],
                        "why_text": res.get("why_text", ""),
                        "Player": res["player"],
                        "Pos": pos,
                        "Team": res["team"],
                        "Matchup": res["game"],
                        "Exp TDs": f"{res['proj']:.2f}",
                        "Sim Prob": f"{res['over_prob']:.1%}",
                        "Fair Payout": f"{res['fair_mult']:.2f}x",
                        "Def Trend": f"{res['def_mult']:.2f}x",
                        "Last 100g (Weighted)": f"{rep[100]['weighted_rate']:.1%}",
                        "Last 500g (Weighted)": f"{rep[500]['weighted_rate']:.1%}",
                        "Flags": res["flags"],
                    })
            render_tiered_attd_plays(td_rows, max_tiers=attd_tiers)

    with mode[7]:
        st.markdown("### 🏆 Pro NFL Classic & Showdown Captain (1.5x) DFS Optimizer")
        dfs_contest_type = st.radio(
            "Contest Format",
            ["Classic 9-Player Main Slate", "⚡ Showdown Single-Game (1 CPT 1.5x + 5 FLEX — TNF/SNF/MNF)"],
            horizontal=True,
            key="nfl_dfs_fmt",
        )
        uploaded_csv = st.file_uploader(
            "Upload DraftKings ('DKSalaries.csv') or FanDuel CSV for Exact Slate Prices",
            type=["csv"],
            key="nfl_csv",
        )
        custom_df = pd.read_csv(uploaded_csv) if uploaded_csv is not None else None

        if "Showdown" in dfs_contest_type:
            df_pool = pro_sim.build_nfl_dfs_pool(ctx, site="DK", custom_csv_df=custom_df)
            games_avail = sorted(df_pool["game"].unique().tolist()) if not df_pool.empty else []

            pt_games = [
                info["game_label"] for info in matchup_map.values()
                if info.get("primetime_slot") in ["TNF", "SNF", "MNF"]
            ]
            default_idx = 0
            if pt_games and pt_games[0] in games_avail:
                default_idx = games_avail.index(pt_games[0])

            c1, c2, c3, c4 = st.columns(4)
            sd_game = c1.selectbox("Showdown Matchup", games_avail, index=default_idx, key="sd_game")
            sd_mode = c2.selectbox("Objective", ["GPP (Ceiling)", "Contrarian Leverage", "Cash (Median)"], key="sd_m")
            sd_m_code = {"GPP (Ceiling)": "gpp", "Contrarian Leverage": "leverage", "Cash (Median)": "cash"}[sd_mode]
            sd_num = c3.slider("Lineups", 1, 15, 3, key="sd_n")
            sd_uniq = c4.slider("Min Unique", 1, 3, 1, key="sd_u")

            g_players = sorted(df_pool[df_pool["game"] == sd_game]["name"].tolist()) if sd_game else []
            lc1, lc2 = st.columns(2)
            sd_lock = lc1.multiselect("🔒 Lock Showdown Players", g_players, key="sd_lock")
            sd_excl = lc2.multiselect("🚫 Exclude Players", [x for x in g_players if x not in sd_lock], key="sd_excl")

            if st.button("🚀 Generate Showdown Captain Lineups", key="run_sd", type="primary"):
                sd_lus = pro_sim.optimize_nfl_showdown_lineups(
                    df_pool, sd_game, mode=sd_m_code, num_lineups=sd_num,
                    min_unique=sd_uniq, locked_names=sd_lock, excluded_names=sd_excl,
                )
                if not sd_lus:
                    st.error("No valid Showdown lineups found under $50,000.")
                else:
                    for idx, lu in enumerate(sd_lus, start=1):
                        lu_head = (
                            f"#### ⚡ Showdown Lineup #{idx} ({sd_game}) — "
                            f"Salary: `${lu['salary'].sum():,} / $50,000` | "
                            f"Median: `{lu['proj'].sum():.1f}` | Ceiling: `{lu['ceiling'].sum():.1f}`"
                        )
                        with st.container(border=True):
                            st.markdown(lu_head)
                            cols = ["slot", "name", "pos", "team", "salary", "proj", "ceiling", "value", "flags"]
                            st.dataframe(lu[cols], use_container_width=True, hide_index=True)
        else:
            c1, c2, c3, c4 = st.columns(4)
            dfs_site = c1.selectbox("DFS Site", ["DraftKings ($50k)", "FanDuel ($60k)"])
            site_code = "DK" if "DraftKings" in dfs_site else "FD"
            dfs_mode = c2.selectbox(
                "Optimization Objective", ["GPP (80th Ceiling)", "Contrarian Leverage", "Cash (Median)"]
            )
            mode_code = {
                "GPP (80th Ceiling)": "gpp",
                "Contrarian Leverage": "leverage",
                "Cash (Median)": "cash",
            }[dfs_mode]
            stack_choice = c3.selectbox(
                "Correlation Stack Rule",
                [
                    "QB + 1 Pass Catcher + Opp Bring-Back",
                    "QB + 2 Pass Catchers + Opp Bring-Back",
                    "QB + 1 Pass Catcher Only",
                    "No Stack",
                ],
            )
            stack_code = {
                "QB + 1 Pass Catcher + Opp Bring-Back": "qb_1_bringback",
                "QB + 2 Pass Catchers + Opp Bring-Back": "qb_2_bringback",
                "QB + 1 Pass Catcher Only": "qb_1",
                "No Stack": "none",
            }[stack_choice]
            num_lu = c4.slider("Lineups to Generate", 1, 20, 3)

            c5, c6, c7, c8 = st.columns(4)
            min_uniq = c5.slider("Min Unique Players", 1, 5, 2)
            max_exp = c6.slider("Max Exposure %", 20, 100, 65) / 100.0
            no_opp_dst = c7.checkbox("Block Opposing vs DST", value=True)
            one_rb = c8.checkbox("Max 1 RB per Team", value=True)

            df_pool = pro_sim.build_nfl_dfs_pool(ctx, site=site_code, custom_csv_df=custom_df)
            all_names = sorted(df_pool["name"].tolist()) if not df_pool.empty else []

            lc1, lc2 = st.columns(2)
            locked = lc1.multiselect("🔒 Lock Core Players", all_names, key="nfl_lock")
            excluded = lc2.multiselect(
                "🚫 Exclude Players", [n for n in all_names if n not in locked], key="nfl_excl"
            )

            if st.button("🚀 Generate Optimal NFL DFS Lineups", key="run_nfl_dfs", type="primary"):
                lineups = pro_sim.optimize_nfl_dfs_lineups(
                    df_pool, site=site_code, mode=mode_code, num_lineups=num_lu,
                    min_unique=min_uniq, max_exposure=max_exp, stack_type=stack_code,
                    no_opp_vs_dst=no_opp_dst, max_1_rb_per_team=one_rb,
                    locked_names=locked, excluded_names=excluded,
                )
                cap = 50000 if site_code == "DK" else 60000
                for idx, lu in enumerate(lineups, start=1):
                    lu_head = (
                        f"#### 🏆 Optimal {site_code} Lineup #{idx} — "
                        f"Salary: `${lu['salary'].sum():,} / ${cap:,}` | "
                        f"Median: `{lu['proj'].sum():.1f} pts` | Ceiling: `{lu['ceiling'].sum():.1f} pts`"
                    )
                    with st.container(border=True):
                        st.markdown(lu_head)
                        cols = ["slot", "name", "pos", "team", "game", "salary", "proj", "ceiling", "est_own", "value", "flags"]
                        st.dataframe(lu[cols], use_container_width=True, hide_index=True)

# =====================================================================
#                             NBA WEB TAB
# =====================================================================
elif sport_tab == "🏀 NBA":
    slate_date = st.sidebar.date_input("NBA Slate Date", value=datetime.now()).strftime("%Y-%m-%d")
    ctx = get_nba(slate_date)
    ctx["nba_df"] = ensure_nba_dk_pts(ctx["nba_df"])
    nba_df = ctx["nba_df"]
    matchup_map = ctx["matchup_map"]

    k1, k2, k3 = st.columns(3)
    k1.metric("NBA Season / Date", f"{ctx['curr_szn']}", slate_date)
    k2.metric("Today's Slate", f"{len(ctx['todays_games'])} Games", "Pace & B2B Adjusted")
    k3.metric("Tracked Record", f"{won_top}W - {lost_top}L", f"{pend_top} Pending")

    mode = st.tabs([
        "🏆 Game Winners",
        "🎬 Play-by-Play Sim",
        "🔍 Single Prop + Why",
        "🎰 Custom Multi-Game Parlay Builder",
        "💎 2x–3x Value Finder",
        "⚡ NBA DFS ($50k)",
    ])

    with mode[0]:
        st.markdown("### 🏆 NBA Straight-Up Game Winner Projections (Pace, B2B & Star-Out Adjusted)")
        c1, c2 = st.columns(2)
        nba_min_wp = c1.slider("Min Win Probability %", 50, 85, 53, key="nba_gw_min") / 100.0
        nba_gw_tiers = c2.slider("Tiered Games to Show", 2, 15, 6, key="nba_gw_tiers")

        if st.button("🚀 Simulate Today's NBA Game Winners", key="run_nba_gw", type="primary"):
            g_res = run_nba_game_winners(ctx)
            g_res = [g for g in g_res if g["Win Prob"] >= nba_min_wp]
            render_tiered_game_winners(g_res, max_tiers=nba_gw_tiers, sport_label="NBA")

    with mode[1]:
        st.markdown("### 🎬 Simulated NBA Possession-by-Possession & Win-Probability Visualizer")
        nba_games_viz = sorted(ctx["todays_games"])
        nvc1, nvc2 = st.columns([2.5, 1])
        nba_viz_game = nvc1.selectbox("Select NBA Matchup to Simulate", nba_games_viz, key="nba_viz_g")
        if "nba_viz_seed" not in st.session_state:
            st.session_state["nba_viz_seed"] = 101
        if nvc2.button("🎲 Simulate New NBA Script", key="nba_viz_btn", type="primary"):
            st.session_state["nba_viz_seed"] += 1

        if nba_viz_game:
            nsim = g_viz.simulate_nba_possession_by_possession(
                ctx, nba_viz_game, seed=st.session_state["nba_viz_seed"]
            )
            nm1, nm2, nm3 = st.columns(3)
            nm1.metric(
                "Simulated Final",
                f"{nsim['away']} {nsim['away_score']} — {nsim['home']} {nsim['home_score']}",
            )
            nm2.metric("Simulated Winner", f"🏆 {nsim['winner']}")
            nm3.metric("Possessions Simulated", len(nsim["timeline_df"]) - 1)

            nch1, nch2 = st.columns(2)
            with nch1:
                st.caption("**Live Win Probability Trajectory (%)**")
                nwp_cols = [f"{nsim['home']} Win %", f"{nsim['away']} Win %"]
                st.line_chart(nsim["timeline_df"].set_index("Possession")[nwp_cols])
            with nch2:
                st.caption("**Running Score Trajectory**")
                nsc_cols = [f"{nsim['home']} Score", f"{nsim['away']} Score"]
                st.line_chart(nsim["timeline_df"].set_index("Possession")[nsc_cols])

            st.markdown("#### 📋 Crunch-Time & Scoring Play Feed")
            st.dataframe(nsim["drives_df"], use_container_width=True, hide_index=True)

            st.markdown("#### 📊 Simulated Box-Score Leaders")
            st.dataframe(nsim["box_df"], use_container_width=True, hide_index=True)

    with mode[2]:
        c1, c2, c3, c4, c5 = st.columns([1.5, 1.3, 1, 1, 1])
        player_in = c1.text_input("Player Name", value="Nikola Jokic")
        stat_in = c2.selectbox(
            "Stat", ["PTS", "REB", "AST", "PRA", "PR", "PA", "RA", "FG3M", "STL", "BLK", "DK_PTS"]
        )
        line_in = c3.number_input("Sportsbook Line", value=26.5, step=0.5)
        nba_odds_in = c4.text_input("Book Odds / Mult", value="-115", key="nba_bk_odds")
        star_out = c5.checkbox("Star OUT (+7%)")

        if st.button("Run 1,000,000 Simulations + Scout Breakdown", key="nba_single", type="primary"):
            p_logs = nba_df[nba_df["PLAYER_NAME"].str.contains(player_in, case=False, na=False)]
            if p_logs.empty:
                st.error(f"No NBA player found matching '{player_in}'.")
            else:
                t_abbr = p_logs.sort_values("GAME_DATE")["TEAM_ABBREVIATION"].iloc[-1]
                opp = matchup_map[t_abbr]["opponent"] if t_abbr in matchup_map else ""
                bump = 1.07 if star_out else 1.0
                res = pro_sim.simulate_nba_prop(ctx, p_logs, opp, stat_in, line_in, manual_bump=bump)
                ev_info = calc_ev_and_kelly(res["over_prob"], nba_odds_in, user_bankroll)

                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric(
                        "Median Projection",
                        f"{res['proj']:.1f}",
                        f"Floor {res['floor']:.1f} / Ceil {res['ceiling']:.1f}",
                    )
                    c2.metric(
                        f"OVER {line_in} Prob",
                        f"{res['over_prob']:.1%}",
                        f"Fair: {res['fair_mult']:.2f}x",
                    )
                    c3.metric(
                        "Expected Value (+EV)",
                        f"{ev_info['ev_pct']:+.1%}",
                        f"Edge: {ev_info['edge_pct']:+.1%}",
                    )
                    c4.metric(
                        "Quarter-Kelly Stake",
                        f"${ev_info['rec_stake']:.2f}",
                        f"Consistency: {res['consistency']:.0%}",
                    )

                    render_scout_box(res.get("why_text", ""))
                    st.caption(f"**Matchup:** {res['game']} | **Script:** {res['script_note']}")

                    b1, b2 = st.columns(2)
                    if b1.button("➕ Add Leg to Cross-Sport Ticket Builder", key="add_nba_leg"):
                        st.session_state["custom_ticket"].append({
                            "sport": "NBA",
                            "player": res["player"],
                            "team": res["team"],
                            "position": "NBA",
                            "game": res["game"],
                            "stat": stat_in,
                            "line": line_in,
                            "over_prob": res["over_prob"],
                        })
                        st.toast(f"Added {res['player']} to Custom Ticket!")
                    if b2.button("📌 Save to Pick Tracker (Auto-Grades Box Score)", key="save_nba_single"):
                        save_tracked_pick(
                            "NBA", "Single Prop", f"{res['player']} OVER {line_in} {stat_in}",
                            res["game"], res["over_prob"], nba_odds_in,
                            ev_info["ev_pct"], ev_info["rec_stake"],
                        )
                        st.toast("Saved pick to Tracker!")

    with mode[3]:
        st.markdown("### 🎰 Personalized NBA Multi-Game Parlay & SGP Builder")
        c1, c2, c3, c4, c5 = st.columns(5)
        min_hr = c1.slider("Min Hit Rate % / Leg", 55, 95, 75, key="nba_hr") / 100.0
        nba_n_legs = c2.selectbox("Legs per Parlay", [2, 3, 4, 5], index=1, key="nba_nlegs")
        nba_max_tix = c3.slider("Tiered Tickets to Show", 1, 8, 4, key="nba_max_tix")
        disc = c4.slider("Line Aggressiveness", 0.70, 1.05, 0.85, 0.05, key="nba_disc")
        skip_bo = c5.checkbox("Skip Blowout Games", value=True, key="nba_bo1")

        all_nba_games = sorted(ctx["todays_games"])
        nba_all_chk = st.checkbox("Select All Today's NBA Games", value=True, key="nba_par_all_chk")
        default_nba_games = all_nba_games if nba_all_chk else all_nba_games[:2]
        selected_nba_games = st.multiselect(
            "Choose NBA Matchups to Include in Parlay Pool (Pick 1 for SGP, multiple games, or All Games):",
            options=all_nba_games,
            default=default_nba_games,
            key="nba_par_multi_games",
        )

        if st.button("🚀 Build Personalized NBA Parlays", key="nba_parlay", type="primary"):
            if not selected_nba_games:
                st.warning("Please select at least one NBA game above.")
            else:
                cutoff = nba_df["GAME_DATE"].max() - pd.Timedelta(days=14)
                active_ids = nba_df[nba_df["GAME_DATE"] >= cutoff]["PLAYER_ID"].unique()
                legs = []
                for pid in active_ids:
                    p_logs = nba_df[nba_df["PLAYER_ID"] == pid].sort_values("GAME_DATE")
                    t = p_logs["TEAM_ABBREVIATION"].iloc[-1]
                    if t not in matchup_map or len(p_logs) < 5:
                        continue
                    if matchup_map[t]["game_label"] not in selected_nba_games:
                        continue
                    if skip_bo and matchup_map[t]["blowout_prob"] >= 0.34:
                        continue
                    h = p_logs[p_logs["MIN"] >= 15.0].tail(12)
                    if len(h) < 5 or h["MIN"].mean() < 20.0:
                        continue
                    for st_col in ["PTS", "REB", "AST", "PRA"]:
                        avg = h[st_col].mean()
                        if (st_col in ["REB", "AST"] and avg < 4.5) or (st_col == "PTS" and avg < 10.0):
                            continue
                        res = pro_sim.simulate_nba_prop(
                            ctx, p_logs, matchup_map[t]["opponent"], st_col, np.floor(avg * disc) + 0.5
                        )
                        if res["over_prob"] >= min_hr:
                            legs.append(res)

                legs.sort(key=lambda x: x["over_prob"], reverse=True)
                is_nba_single = len(selected_nba_games) == 1
                render_parlay_tickets(
                    legs, n_legs=nba_n_legs, max_parlays=nba_max_tix,
                    is_single_game=is_nba_single, sport_label="NBA",
                )

    with mode[4]:
        st.markdown("### 💎 Tiered NBA 2x–3x Multiplier Value Finder")
        c1, c2, c3, c4 = st.columns(4)
        p_min = c1.slider("Min Hit Rate %", 20, 45, 30, key="nba_v1") / 100.0
        p_max = c2.slider("Max Hit Rate %", 35, 60, 50, key="nba_v2") / 100.0
        nba_val_tiers = c3.slider("Tiered Plays", 2, 10, 6, key="nba_v_tiers")
        skip_bo_v = c4.checkbox("Skip Blowout Games", value=True, key="nba_bo2")

        if st.button("🚀 Find Tiered NBA 2x–3x Value Plays", key="nba_val", type="primary"):
            cutoff = nba_df["GAME_DATE"].max() - pd.Timedelta(days=14)
            active_ids = nba_df[nba_df["GAME_DATE"] >= cutoff]["PLAYER_ID"].unique()
            rows = []
            for pid in active_ids:
                p_logs = nba_df[nba_df["PLAYER_ID"] == pid].sort_values("GAME_DATE")
                t = p_logs["TEAM_ABBREVIATION"].iloc[-1]
                if t not in matchup_map or len(p_logs) < 5:
                    continue
                if skip_bo_v and matchup_map[t]["blowout_prob"] >= 0.34:
                    continue
                h = p_logs[p_logs["MIN"] >= 15.0].tail(12)
                if len(h) < 5 or h["MIN"].mean() < 22.0:
                    continue
                for st_col in ["PTS", "REB", "AST", "PRA"]:
                    rec_avg = h[st_col].tail(5).mean()
                    two_yr_avg = h[st_col].mean()
                    if (st_col in ["REB", "AST"] and rec_avg < 4.5) or (st_col == "PTS" and rec_avg < 11.0):
                        continue
                    for mult in [1.12, 1.24]:
                        alt_line = np.floor(rec_avg * mult) + 0.5
                        res = pro_sim.simulate_nba_prop(ctx, p_logs, matchup_map[t]["opponent"], st_col, alt_line)
                        if p_min <= res["over_prob"] <= p_max:
                            rep = pro_sim.generate_100_500_report(
                                nba_df, ["GAME_DATE"], st_col, alt_line, nba_df["PLAYER_NAME"] == res["player"]
                            )
                            form_ratio = rec_avg / max(two_yr_avg, 1.0)
                            edge_score = float(
                                res["over_prob"] * res["def_mult"] * res["script_mult"] * (0.9 + 0.1 * form_ratio)
                            )
                            rows.append({
                                "value_score": edge_score,
                                "raw_prob": res["over_prob"],
                                "why_text": res.get("why_text", ""),
                                "Player": res["player"],
                                "Team": res["team"],
                                "Matchup": res["game"],
                                "Stat": st_col,
                                "Alt Line": alt_line,
                                "Median Proj": round(res["proj"], 1),
                                "Sim Prob": f"{res['over_prob']:.1%}",
                                "Fair Payout": f"{res['fair_mult']:.2f}x",
                                "Form Trend": f"{form_ratio:.2f}x",
                                "Last 100g (Weighted)": f"{rep[100]['weighted_rate']:.1%}",
                                "Last 500g (Weighted)": f"{rep[500]['weighted_rate']:.1%}",
                                "Flags": res["flags"],
                            })
            render_tiered_value_plays(rows, max_tiers=nba_val_tiers, sport_label="NBA")

    with mode[5]:
        st.markdown("### 🏆 NBA DFS Lineup Builder (8-Player Roster under $50,000)")
        nba_csv = st.file_uploader(
            "Upload DraftKings ('DKSalaries.csv') or FanDuel NBA CSV for Exact Prices",
            type=["csv"],
            key="nba_csv",
        )
        nba_custom_df = pd.read_csv(nba_csv) if nba_csv is not None else None

        c1, c2, c3, c4 = st.columns(4)
        nba_dfs_mode = c1.selectbox("Objective", ["GPP (80th Ceiling)", "Contrarian Leverage", "Cash (Median)"], key="nba_dfs_m")
        m_code = {"GPP (80th Ceiling)": "gpp", "Contrarian Leverage": "leverage", "Cash (Median)": "cash"}[nba_dfs_mode]
        nba_num_lu = c2.slider("Lineups", 1, 15, 3, key="nba_dfs_n")
        nba_min_u = c3.slider("Min Unique", 1, 4, 2, key="nba_dfs_u")
        nba_max_e = c4.slider("Max Exposure %", 25, 100, 65, key="nba_dfs_e") / 100.0

        nba_pool = pro_sim.build_nba_dfs_pool(ctx, custom_csv_df=nba_custom_df)
        nba_names = sorted(nba_pool["name"].tolist()) if not nba_pool.empty else []

        lc1, lc2 = st.columns(2)
        nba_locked = lc1.multiselect("🔒 Lock NBA Core", nba_names, key="nba_lock")
        nba_excl = lc2.multiselect("🚫 Exclude NBA Players", [n for n in nba_names if n not in nba_locked], key="nba_excl")

        if st.button("🚀 Generate Optimal NBA DFS Lineups", key="run_nba_dfs", type="primary"):
            lus = pro_sim.optimize_nba_dfs_lineups(
                nba_pool, mode=m_code, num_lineups=nba_num_lu,
                min_unique=nba_min_u, max_exposure=nba_max_e,
                locked_names=nba_locked, excluded_names=nba_excl,
            )
            for idx, lu in enumerate(lus, start=1):
                lu_head = (
                    f"#### 🏆 Optimal NBA Lineup #{idx} — "
                    f"Salary: `${lu['salary'].sum():,} / $50,000` | "
                    f"Median DK Pts: `{lu['proj'].sum():.1f}` | Ceiling: `{lu['ceiling'].sum():.1f}`"
                )
                with st.container(border=True):
                    st.markdown(lu_head)
                    cols = ["slot", "name", "team", "game", "salary", "proj", "ceiling", "est_own", "value", "flags"]
                    st.dataframe(lu[cols], use_container_width=True, hide_index=True)

# =====================================================================
#                     MEN'S COLLEGE BASKETBALL TAB
# =====================================================================
elif sport_tab == "🎓 Men's College Basketball":
    slate_date = st.sidebar.date_input("NCAAB Slate Date", value=datetime.now()).strftime("%Y-%m-%d")
    ctx = get_ncaab(slate_date)
    st.subheader(f"Men's College Basketball — {slate_date} ({len(ctx['todays_games'])} D1 Games)")
    st.caption("Opponent-Adjusted Efficiency (SOS), Tempo-Adjusted Possessions & Short-Rest/B2B Fatigue")

    c1, c2 = st.columns(2)
    cbb_min_wp = c1.slider("Min Winner Confidence %", 52, 90, 62, key="cbb_min_wp") / 100.0
    cbb_tiers = c2.slider("Tiered Winners to Show", 2, 12, 6, key="cbb_tiers")

    if st.button("🚀 Simulate Today's CBB Straight-Up Winners (1M Sims/Game)", type="primary"):
        winner_cards = []
        rows = []
        tight_dog_rows = []
        for g in ctx["game_list"]:
            res = col_sim.simulate_ncaab_game(g)
            w_prob = res.get("win_prob", res.get("best_side_prob", 0.5))
            winner_name = res.get("winner", res.get("best_side", "").split()[0])
            fair_ml = res.get("fair_ml", _prob_to_ml(w_prob))
            fair_pay = res.get("fair_payout", f"{round(1.0 / max(w_prob, 0.01), 2):.2f}x")
            flags_txt = res.get("flags", "SOS & Tempo Adjusted")

            h_wp_str = f"{w_prob:.1%}" if winner_name == res["home"] else f"{1.0 - w_prob:.1%}"
            a_wp_str = f"{w_prob:.1%}" if winner_name == res["away"] else f"{1.0 - w_prob:.1%}"

            if w_prob >= cbb_min_wp:
                winner_cards.append({
                    "Matchup": res["game"],
                    "Projected Winner": winner_name,
                    "Win Prob": w_prob,
                    "Fair Moneyline": fair_ml,
                    "Fair Payout": fair_pay,
                    "Proj Score": res["proj_score"],
                    "Home Win %": h_wp_str,
                    "Away Win %": a_wp_str,
                    "Flags": flags_txt,
                })
            rows.append({
                "Matchup": res["game"],
                "Projected Winner": winner_name,
                "Win Prob": f"{w_prob:.1%}",
                "Fair ML": fair_ml,
                "Proj Score": res["proj_score"],
                "Vegas Line": f"{res['home']} {res['spread_line']:+.1f}",
                "Best Spread": res["best_side"],
                "Flags": flags_txt,
            })
            if res.get("is_tight_dog"):
                tight_dog_rows.append({
                    "Underdog": res["dog_label"],
                    "Matchup": res["game"],
                    "Proj Score": res["proj_score"],
                    "Outright Win %": res["dog_win_prob"],
                    "Fair Payout": f"{res['dog_fair_mult']:.2f}x",
                })

        winner_cards.sort(key=lambda x: x["Win Prob"], reverse=True)
        render_tiered_game_winners(winner_cards, max_tiers=cbb_tiers, sport_label="Men's CBB")

        if tight_dog_rows:
            st.markdown("### 🐕 Tight-Spread Underdog Outright Win Probabilities (Spread ≤ 3.5)")
            df_dogs = pd.DataFrame(tight_dog_rows).sort_values("Outright Win %", ascending=False)
            df_dogs["Outright Win %"] = df_dogs["Outright Win %"].map(lambda x: f"{x:.1%}")
            st.dataframe(df_dogs, use_container_width=True, hide_index=True)

        if rows:
            with st.expander("📊 View Full D1 Slate Winner & Spread Board"):
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# =====================================================================
#                        COLLEGE FOOTBALL TAB
# =====================================================================
elif sport_tab == "🏟️ College Football":
    ctx = get_ncaaf()
    n_cfb = len(ctx["upcoming_games"])
    st.subheader(f"College Football FBS — Season {ctx['curr_szn']} ({n_cfb} Upcoming Games)")

    c1, c2 = st.columns(2)
    cfb_min_wp = c1.slider("Min Winner Confidence %", 50, 90, 58, key="cfb_min_wp") / 100.0
    cfb_tiers = c2.slider("Tiered Winners to Show", 2, 12, 6, key="cfb_tiers")

    if st.button("🚀 Simulate All Upcoming CFB Winners & Spreads (1M Sims/Game)", type="primary"):
        winner_cards = []
        rows = []
        for g in ctx["upcoming_games"]:
            res = col_sim.simulate_cfb_game(ctx, g)
            w_prob = res.get("win_prob", res.get("best_side_prob", 0.5))
            winner_name = res.get("winner", res.get("best_side", "").split()[0])
            fair_ml = res.get("fair_ml", _prob_to_ml(w_prob))
            fair_pay = res.get("fair_payout", f"{round(1.0 / max(w_prob, 0.01), 2):.2f}x")

            h_wp_str = f"{w_prob:.1%}" if winner_name == res["home"] else f"{1.0 - w_prob:.1%}"
            a_wp_str = f"{w_prob:.1%}" if winner_name == res["away"] else f"{1.0 - w_prob:.1%}"

            if w_prob >= cfb_min_wp:
                winner_cards.append({
                    "Matchup": res["game"],
                    "Projected Winner": winner_name,
                    "Win Prob": w_prob,
                    "Fair Moneyline": fair_ml,
                    "Fair Payout": fair_pay,
                    "Proj Score": res["proj_score"],
                    "Home Win %": h_wp_str,
                    "Away Win %": a_wp_str,
                    "Flags": f"Blowout Risk: {res['blowout_prob']:.0%}",
                })
            rows.append({
                "Matchup": res["game"],
                "Projected Winner": winner_name,
                "Win Prob": f"{w_prob:.1%}",
                "Fair ML": fair_ml,
                "Proj Score": res["proj_score"],
                "Vegas Line": f"{res['home']} {res['spread_line']:+.1f}",
                "Best Side": res["best_side"],
                "Cover Prob": f"{res['best_side_prob']:.1%}",
            })
        winner_cards.sort(key=lambda x: x["Win Prob"], reverse=True)
        render_tiered_game_winners(winner_cards, max_tiers=cfb_tiers, sport_label="College Football")

        if rows:
            with st.expander("📊 View Full FBS Slate Winner & Spread Board"):
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# =====================================================================
#             CROSS-SPORT TICKET BUILDER & +EV LAB
# =====================================================================
elif sport_tab == "🔗 Cross-Sport Ticket Builder & +EV Lab":
    st.subheader("🔗 Cross-Sport Correlated Ticket Builder & Sportsbook +EV Calculator")
    st.caption(
        "Combine NFL + NBA legs from Single Prop tabs into a custom correlated ticket, "
        "or plug in any sportsbook odds/multiplier to check +EV and Kelly sizing."
    )

    with st.container(border=True):
        st.markdown("#### 🧮 Standalone Sportsbook +EV & Quarter-Kelly Calculator")
        ec1, ec2, ec3, ec4 = st.columns(4)
        sim_p_in = ec1.slider("Model Win / Hit Prob %", 10, 95, 62, key="ev_lab_p") / 100.0
        book_p_in = ec2.text_input("Sportsbook Odds or Payout (e.g. -110, +140, 3.0x)", value="-110", key="ev_lab_o")
        ev_res = calc_ev_and_kelly(sim_p_in, book_p_in, user_bankroll)
        ec3.metric("Expected Value (+EV)", f"{ev_res['ev_pct']:+.1%}", f"Implied: {ev_res['implied_prob']:.1%}")
        ec4.metric("Recommended Stake", f"${ev_res['rec_stake']:.2f}", f"Bankroll: ${user_bankroll:,.0f}")

    st.markdown("---")
    st.markdown("#### 🎟️ Custom Cross-Sport / Same-Game Parlay Ticket")
    ticket = st.session_state.get("custom_ticket", [])
    if not ticket:
        st.info(
            "Your custom ticket is empty. Go to **NFL → Single Prop + Why** or **NBA → Single Prop + Why** "
            "and click **➕ Add Leg to Cross-Sport Ticket Builder** to assemble a custom slip."
        )
    else:
        t_df = pd.DataFrame(ticket)
        st.dataframe(t_df, use_container_width=True, hide_index=True)

        raw_joint = float(np.prod([x["over_prob"] for x in ticket]))
        corr_mult = 1.0
        notes = []
        qbs = [x for x in ticket if x.get("position") == "QB" and x.get("stat") == "passing_yards"]
        for qb in qbs:
            if any(
                x.get("team") == qb.get("team")
                and x.get("position") in ["WR", "TE"]
                and x.get("stat") in ["receiving_yards", "receptions", "rush_rec_yards"]
                for x in ticket
            ):
                corr_mult *= 1.06
                notes.append("QB + Receiver Stack (+6% Correlation Boost)")

        rbs = [
            x for x in ticket
            if x.get("position") == "RB" and x.get("stat") in ["rushing_yards", "rush_rec_yards"]
        ]
        if len(rbs) >= 2 and len({x.get("game") for x in rbs}) == 1 and len({x.get("team") for x in rbs}) >= 2:
            corr_mult *= 0.94
            notes.append("Opposing RBs in Same Game (-6% Game-Script Conflict)")

        joint_prob = float(np.clip(raw_joint * corr_mult, 0.005, 0.95))
        fair_mult = round(1.0 / joint_prob, 2)
        slip_payout = st.text_input(
            "Sportsbook / DFS App Parlay Payout (e.g., 3.0x, 6.0x, +450)", value=f"{fair_mult:.2f}x"
        )
        slip_ev = calc_ev_and_kelly(joint_prob, slip_payout, user_bankroll)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Correlated Hit Prob", f"{joint_prob:.1%}", f"Fair Payout: {fair_mult:.2f}x")
        m2.metric("Ticket +EV %", f"{slip_ev['ev_pct']:+.1%}", f"Edge: {slip_ev['edge_pct']:+.1%}")
        m3.metric("Quarter-Kelly Stake", f"${slip_ev['rec_stake']:.2f}")
        m4.metric("Correlation Notes", notes[0] if notes else "Independent Legs")

        c_act1, c_act2 = st.columns(2)
        if c_act1.button("📌 Save Custom Ticket to Pick Tracker", type="primary"):
            desc = " + ".join([f"[{x['sport']}] {x['player']} O{x['line']} {x['stat']}" for x in ticket])
            save_tracked_pick(
                "Cross-Sport", f"{len(ticket)}-Leg Custom", desc,
                "Multi-Sport", joint_prob, slip_payout, slip_ev["ev_pct"], slip_ev["rec_stake"],
            )
            st.success("Custom ticket saved to Pick Tracker!")
        if c_act2.button("🗑️ Clear Custom Ticket"):
            st.session_state["custom_ticket"] = []
            st.rerun()

# =====================================================================
#                 PICK TRACKER & ESPN AUTO-GRADER
# =====================================================================
elif "Pick Tracker" in sport_tab:
    st.subheader("📒 Automated Pick Tracker & ESPN Box-Score Auto-Grader")
    st.caption(
        "Automatically grades completed Game Winners, Single Props, 2x–3x Alt Props & Anytime TDs "
        "against official ESPN box scores—or edit statuses directly in the table below."
    )

    col_g1, col_g2 = st.columns([1.4, 3])
    if col_g1.button("🔄 Auto-Grade Completed Games & Props via ESPN", type="primary"):
        df_graded, n_gr = auto_grade_pending_picks()
        if n_gr > 0:
            st.success(f"Auto-graded {n_gr} completed pick(s) from ESPN box scores!")
        else:
            st.info("No new completed picks ready to grade yet.")

    df_picks = load_tracked_picks()
    if df_picks.empty:
        st.info("No tracked picks yet. Click **📌 Track** on any Game Winner, Parlay, Value Play, or Anytime TD card.")
    else:
        won = int((df_picks["Status"] == "WON ✅").sum())
        lost = int((df_picks["Status"] == "LOST ❌").sum())
        pend = int((df_picks["Status"] == "Pending").sum())
        win_rate = (won / (won + lost)) if (won + lost) > 0 else 0.0

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Tracked", len(df_picks))
        s2.metric("Record (W - L)", f"{won} - {lost}", f"{win_rate:.1%} Win Rate")
        s3.metric("Pending", pend)
        s4.metric("Avg Model Prob", f"{df_picks['Sim_Prob'].mean():.1f}%")

        edited_df = st.data_editor(
            df_picks,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Status": st.column_config.SelectboxColumn(
                    "Status",
                    options=["Pending", "WON ✅", "LOST ❌", "PUSH ➖"],
                    required=True,
                )
            },
            key="tracker_editor",
        )
        c_save, c_clear = st.columns(2)
        if c_save.button("💾 Save Manual Edits"):
            edited_df.to_csv(PICKS_LOG_FILE, index=False)
            st.success("Tracker updates saved!")
        if c_clear.button("🗑️ Clear Pick History"):
            if os.path.exists(PICKS_LOG_FILE):
                os.remove(PICKS_LOG_FILE)
            st.rerun()