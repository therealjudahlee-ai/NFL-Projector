import numpy as np
import pandas as pd


def _get_nfl_roster_actors(nfl_ctx, team_abbr):
    """Pulls real active QB, RB, and WR/TE names for realistic drive-by-drive plays."""
    reg_stats = nfl_ctx["reg_stats"]
    team_col = nfl_ctx["team_col"]
    out_players = nfl_ctx.get("out_players", set())
    active_map = nfl_ctx.get("active_roster_team", {})

    recent = reg_stats[
        (reg_stats["season"] == nfl_ctx["season"])
        & (reg_stats["week"] >= max(1, nfl_ctx["week"] - 5))
    ].copy()

    def _norm(s):
        return "".join(ch for ch in str(s).lower() if ch.isalnum() or ch.isspace()).strip()

    if active_map:
        recent["_curr_tm"] = recent["player_display_name"].apply(
            lambda x: active_map.get(_norm(x), "")
        )
        t_df = recent[recent["_curr_tm"] == team_abbr]
        if t_df.empty:
            t_df = recent[recent[team_col] == team_abbr]
    else:
        t_df = recent[recent[team_col] == team_abbr]

    t_df = t_df[~t_df["player_display_name"].apply(lambda x: _norm(x) in out_players)]

    qbs = t_df[t_df["position"] == "QB"].groupby("player_display_name")["attempts"].sum().sort_values(ascending=False)
    rbs = t_df[t_df["position"] == "RB"].groupby("player_display_name")["carries"].sum().sort_values(ascending=False)
    wrs = t_df[t_df["position"].isin(["WR", "TE"])].groupby("player_display_name")["targets"].sum().sort_values(ascending=False)

    qb = qbs.index[0] if not qbs.empty else f"{team_abbr} QB1"
    rb_list = list(rbs.index[:2]) or [f"{team_abbr} RB1"]
    wr_list = list(wrs.index[:3]) or [f"{team_abbr} WR1", f"{team_abbr} TE1"]
    return {"QB": qb, "RBs": rb_list, "WRs": wr_list}


def simulate_nfl_drive_by_drive(nfl_ctx, game_label, seed=None):
    """Simulates a full 60-minute NFL game drive-by-drive with real players, weather & win-prob curve."""
    rng = np.random.default_rng(seed)
    matchup_map = nfl_ctx["matchup_map"]
    parts = game_label.split(" @ ")
    away, home = parts[0].strip(), parts[1].strip()

    h_info = matchup_map.get(home, {})
    a_info = matchup_map.get(away, {})
    h_exp = float(h_info.get("proj_home_pts", 22.5))
    a_exp = float(h_info.get("proj_away_pts", 21.0))
    wind = float(h_info.get("wind", 5.0))
    is_bad_wx = bool(h_info.get("is_bad_weather", False))
    wx_str = h_info.get("wx_severity", "Clear")

    h_actors = _get_nfl_roster_actors(nfl_ctx, home)
    a_actors = _get_nfl_roster_actors(nfl_ctx, away)

    # Box-score accumulators
    box = {
        h_actors["QB"]: {"Team": home, "Pos": "QB", "Pass Yds": 0, "Pass TD": 0, "INT": 0, "Rush Yds": 0, "Rec": 0, "Rec Yds": 0, "Total TD": 0},
        a_actors["QB"]: {"Team": away, "Pos": "QB", "Pass Yds": 0, "Pass TD": 0, "INT": 0, "Rush Yds": 0, "Rec": 0, "Rec Yds": 0, "Total TD": 0},
    }
    for tm, act in [(home, h_actors), (away, a_actors)]:
        for rb in act["RBs"]:
            box[rb] = {"Team": tm, "Pos": "RB", "Pass Yds": 0, "Pass TD": 0, "INT": 0, "Rush Yds": 0, "Rec": 0, "Rec Yds": 0, "Total TD": 0}
        for wr in act["WRs"]:
            box[wr] = {"Team": tm, "Pos": "WR/TE", "Pass Yds": 0, "Pass TD": 0, "INT": 0, "Rush Yds": 0, "Rec": 0, "Rec Yds": 0, "Total TD": 0}

    # ~22 total drives per game (11 per team)
    h_td_rate = np.clip((h_exp / 11.0) / 7.2, 0.14, 0.45)
    a_td_rate = np.clip((a_exp / 11.0) / 7.2, 0.14, 0.45)
    fg_rate = 0.12 if wind >= 18.0 else 0.18

    h_score, a_score = 0, 0
    poss_team = away if rng.random() < 0.5 else home
    sec_rem = 3600
    drive_num = 0

    timeline = [{"Drive": 0, "Clock": "Q1 15:00", f"{home} Score": 0, f"{away} Score": 0, f"{home} Win %": 52.0, f"{away} Win %": 48.0}]
    drives_log = []

    while sec_rem > 40 and drive_num < 26:
        drive_num += 1
        qtr = min(4, 4 - ((sec_rem - 1) // 900))
        q_sec = sec_rem % 900
        if q_sec == 0:
            q_sec = 900
        clock_str = f"Q{qtr} {q_sec // 60:02d}:{q_sec % 60:02d}"

        is_home_off = (poss_team == home)
        act = h_actors if is_home_off else a_actors
        td_p = h_td_rate if is_home_off else a_td_rate

        drive_time = int(rng.integers(95, 235))
        sec_rem = max(0, sec_rem - drive_time)

        roll = rng.random()
        pass_bias = 0.46 if is_bad_wx else 0.58

        # Simulate 2-3 highlight plays inside the drive
        n_plays = int(rng.integers(2, 5))
        play_snippets = []
        drive_yds = 0

        for _ in range(n_plays):
            if rng.random() < pass_bias:
                rec_target = str(rng.choice(act["WRs"]))
                gain = int(np.clip(rng.normal(13.5, 8.0), 3, 44))
                drive_yds += gain
                box[act["QB"]]["Pass Yds"] += gain
                box[rec_target]["Rec"] += 1
                box[rec_target]["Rec Yds"] += gain
                play_snippets.append(f"{act['QB']} {gain}-yd pass to {rec_target}")
            else:
                runner = str(rng.choice(act["RBs"]))
                gain = int(np.clip(rng.normal(6.2, 4.5), 1, 26))
                drive_yds += gain
                box[runner]["Rush Yds"] += gain
                play_snippets.append(f"{runner} {gain}-yd rush")

        if roll < td_p:
            # Touchdown drive
            if rng.random() < pass_bias:
                scorer = str(rng.choice(act["WRs"]))
                td_yds = int(rng.integers(4, 32))
                box[act["QB"]]["Pass Yds"] += td_yds
                box[act["QB"]]["Pass TD"] += 1
                box[scorer]["Rec"] += 1
                box[scorer]["Rec Yds"] += td_yds
                box[scorer]["Total TD"] += 1
                scoring_play = f"🏈 TOUCHDOWN! {act['QB']} {td_yds}-yd TD pass to {scorer}"
            else:
                scorer = str(rng.choice(act["RBs"]))
                td_yds = int(rng.integers(1, 18))
                box[scorer]["Rush Yds"] += td_yds
                box[scorer]["Total TD"] += 1
                scoring_play = f"🏈 TOUCHDOWN! {scorer} {td_yds}-yd rushing TD"

            xp_good = rng.random() < (0.86 if wind >= 18.0 else 0.95)
            pts_added = 7 if xp_good else 6
            if is_home_off:
                h_score += pts_added
            else:
                a_score += pts_added
            outcome = f"{scoring_play} ({'XP Good' if xp_good else 'XP Missed'})"
            plays_txt = " → ".join(play_snippets[:2] + [outcome])

        elif roll < (td_p + fg_rate):
            fg_dist = int(rng.integers(27, 54))
            make_prob = 0.85 - (0.012 if wind >= 16.0 else 0.0) - max(0, (fg_dist - 40) * 0.015)
            if rng.random() < make_prob:
                if is_home_off:
                    h_score += 3
                else:
                    a_score += 3
                outcome = f"🎯 {fg_dist}-yd Field Goal GOOD"
            else:
                outcome = f"❌ {fg_dist}-yd Field Goal MISSED ({wx_str})"
            plays_txt = " → ".join(play_snippets[:2] + [outcome])

        elif roll < (td_p + fg_rate + 0.11):
            if rng.random() < 0.65:
                box[act["QB"]]["INT"] += 1
                outcome = f"🚨 INTERCEPTED! {act['QB']} pass picked off"
            else:
                fumb_p = str(rng.choice(act["RBs"]))
                outcome = f"🚨 FUMBLE LOST by {fumb_p}!"
            plays_txt = " → ".join(play_snippets[:1] + [outcome])
        else:
            outcome = f"Punt after {drive_yds}-yd drive"
            plays_txt = " → ".join(play_snippets[:2] + [outcome])

        # Compute live win probability from current margin + remaining clock + pregame prior
        margin = h_score - a_score
        time_frac = max(sec_rem / 3600.0, 0.02)
        prior_edge = (h_exp - a_exp) * time_frac
        rem_std = max(11.5 * np.sqrt(time_frac), 1.8)
        z = (margin + prior_edge) / rem_std
        h_wp = float(np.clip(0.5 * (1.0 + np.math.erf(z / np.sqrt(2.0))), 0.01, 0.99))
        a_wp = 1.0 - h_wp

        timeline.append({
            "Drive": drive_num,
            "Clock": clock_str,
            f"{home} Score": h_score,
            f"{away} Score": a_score,
            f"{home} Win %": round(h_wp * 100.0, 1),
            f"{away} Win %": round(a_wp * 100.0, 1),
        })
        drives_log.append({
            "Drive": f"#{drive_num}",
            "Clock": clock_str,
            "Offense": poss_team,
            "Drive Summary & Key Plays": plays_txt,
            "Score": f"{away} {a_score} - {home} {h_score}",
            "Win Prob": f"{home} {h_wp:.0%} | {away} {a_wp:.0%}",
        })
        poss_team = away if is_home_off else home

    # Overtime tiebreaker if tied at 0:00
    if h_score == a_score:
        ot_winner = home if rng.random() < 0.52 else away
        if ot_winner == home:
            h_score += 3
            h_wp, a_wp = 1.0, 0.0
        else:
            a_score += 3
            h_wp, a_wp = 0.0, 1.0
        drives_log.append({
            "Drive": "OT",
            "Clock": "OT Final",
            "Offense": ot_winner,
            "Drive Summary & Key Plays": f"⚡ OVERTIME WINNER! {ot_winner} drills walk-off 38-yd Field Goal",
            "Score": f"{away} {a_score} - {home} {h_score}",
            "Win Prob": f"{home} {h_wp:.0%} | {away} {a_wp:.0%}",
        })
        timeline.append({
            "Drive": drive_num + 1,
            "Clock": "OT Final",
            f"{home} Score": h_score,
            f"{away} Score": a_score,
            f"{home} Win %": round(h_wp * 100.0, 1),
            f"{away} Win %": round(a_wp * 100.0, 1),
        })

    box_df = pd.DataFrame.from_dict(box, orient="index").reset_index().rename(columns={"index": "Player"})
    box_df = box_df[(box_df["Pass Yds"] > 0) | (box_df["Rush Yds"] > 0) | (box_df["Rec Yds"] > 0)]
    box_df = box_df.sort_values(["Total TD", "Pass Yds", "Rush Yds", "Rec Yds"], ascending=False)

    return {
        "home": home,
        "away": away,
        "home_score": h_score,
        "away_score": a_score,
        "winner": home if h_score > a_score else away,
        "weather": wx_str,
        "timeline_df": pd.DataFrame(timeline),
        "drives_df": pd.DataFrame(drives_log),
        "box_df": box_df,
    }


def simulate_nba_possession_by_possession(nba_ctx, game_label, seed=None):
    """Simulates a 48-minute NBA game possession-by-possession with real stars, pace & win-prob curve."""
    rng = np.random.default_rng(seed)
    nba_df = nba_ctx["nba_df"]
    matchup_map = nba_ctx["matchup_map"]
    parts = game_label.split(" @ ")
    away, home = parts[0].strip(), parts[1].strip()

    h_info = matchup_map.get(home, {})
    h_exp = float(h_info.get("proj_home_pts", 114.0))
    a_exp = float(h_info.get("proj_away_pts", 112.0))
    pace_ratio = float(h_info.get("pace_ratio", 1.0))

    cutoff = nba_df["GAME_DATE"].max() - pd.Timedelta(days=18)
    rec = nba_df[nba_df["GAME_DATE"] >= cutoff]

    def _top_players(tm):
        sub = rec[rec["TEAM_ABBREVIATION"] == tm].groupby("PLAYER_NAME")["PTS"].mean().sort_values(ascending=False)
        return list(sub.index[:5]) or [f"{tm} Star 1", f"{tm} Star 2", f"{tm} Star 3"]

    h_players, a_players = _top_players(home), _top_players(away)
    box = {p: {"Team": home, "PTS": 0, "REB": 0, "AST": 0, "3PM": 0} for p in h_players}
    for p in a_players:
        box[p] = {"Team": away, "PTS": 0, "REB": 0, "AST": 0, "3PM": 0}

    n_turns = int(round(98 * pace_ratio))
    h_ppp = h_exp / max(n_turns, 85)
    a_ppp = a_exp / max(n_turns, 85)

    h_score, a_score = 0, 0
    timeline = [{"Possession": 0, "Clock": "Q1 12:00", f"{home} Score": 0, f"{away} Score": 0, f"{home} Win %": 54.0, f"{away} Win %": 46.0}]
    feed = []

    for turn in range(1, n_turns + 1):
        sec_rem = max(0, int(2880 * (1.0 - (turn / n_turns))))
        qtr = min(4, 4 - ((sec_rem - 1) // 720)) if sec_rem > 0 else 4
        q_sec = sec_rem % 720
        clock_str = f"Q{qtr} {q_sec // 60:02d}:{q_sec % 60:02d}"

        for tm, plist, ppp, def_list in [(away, a_players, a_ppp, h_players), (home, h_players, h_ppp, a_players)]:
            scorer = str(rng.choice(plist, p=[0.32, 0.25, 0.18, 0.14, 0.11][:len(plist)]))
            passer = str(rng.choice([x for x in plist if x != scorer] or plist))
            r = rng.random()
            p3 = ppp * 0.14
            p2 = ppp * 0.34
            if r < p3:
                pts = 3
                box[scorer]["PTS"] += 3
                box[scorer]["3PM"] += 1
                if rng.random() < 0.72:
                    box[passer]["AST"] += 1
                    ev_txt = f"👌 {scorer} 3PT splash (ast. {passer})"
                else:
                    ev_txt = f"👌 {scorer} step-back 3PT"
            elif r < (p3 + p2):
                pts = 2
                box[scorer]["PTS"] += 2
                if rng.random() < 0.58:
                    box[passer]["AST"] += 1
                    ev_txt = f"🏀 {scorer} layup/jumper (ast. {passer})"
                else:
                    ev_txt = f"🏀 {scorer} driving bucket"
            else:
                pts = 0
                reb_p = str(rng.choice(def_list))
                box[reb_p]["REB"] += 1
                ev_txt = f"Missed shot — {reb_p} defensive rebound"

            if tm == home:
                h_score += pts
            else:
                a_score += pts

            if pts > 0 or turn >= (n_turns - 8):
                margin = h_score - a_score
                t_frac = max(sec_rem / 2880.0, 0.015)
                z = (margin + (h_exp - a_exp) * t_frac) / max(12.0 * np.sqrt(t_frac), 1.6)
                h_wp = float(np.clip(0.5 * (1.0 + np.math.erf(z / np.sqrt(2.0))), 0.01, 0.99))
                feed.append({
                    "Clock": clock_str,
                    "Team": tm,
                    "Play": ev_txt,
                    "Score": f"{away} {a_score} - {home} {h_score}",
                    "Win Prob": f"{home} {h_wp:.0%} | {away} {1.0 - h_wp:.0%}",
                })

        margin = h_score - a_score
        t_frac = max(sec_rem / 2880.0, 0.015)
        z = (margin + (h_exp - a_exp) * t_frac) / max(12.0 * np.sqrt(t_frac), 1.6)
        h_wp = float(np.clip(0.5 * (1.0 + np.math.erf(z / np.sqrt(2.0))), 0.01, 0.99))
        timeline.append({
            "Possession": turn,
            "Clock": clock_str,
            f"{home} Score": h_score,
            f"{away} Score": a_score,
            f"{home} Win %": round(h_wp * 100.0, 1),
            f"{away} Win %": round((1.0 - h_wp) * 100.0, 1),
        })

    if h_score == a_score:
        if rng.random() < 0.53:
            h_score += 3
        else:
            a_score += 3

    box_df = pd.DataFrame.from_dict(box, orient="index").reset_index().rename(columns={"index": "Player"})
    box_df = box_df.sort_values(["PTS", "REB", "AST"], ascending=False)
    return {
        "home": home,
        "away": away,
        "home_score": h_score,
        "away_score": a_score,
        "winner": home if h_score > a_score else away,
        "timeline_df": pd.DataFrame(timeline),
        "drives_df": pd.DataFrame(feed).tail(45),
        "box_df": box_df,
    }