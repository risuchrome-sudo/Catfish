#!/usr/bin/env python3
"""Catfish autonomous learning cycle.

Plays the day's training games against Stockfish, analyzes them for weaknesses,
proposes a change to the hand-evaluation weights (or a fine-tuned NNUE net),
tests it against the currently accepted version in the arena, and keeps it
only when fresh-seed confirmations show a real improvement.

Reuses tools/arena.py (matches), tools/analyze.py (Stockfish blunder
classification), tools/distill.py and tools/train.py (NNUE data and training).
The stable engine binary is never modified: candidates are runtime `Tune`
overrides (ev_* keys) or candidate net files loaded through `NnueFile`, and
every accepted version is archived under <work_dir>/versions/ before the
active configuration changes.

  python3 tools/autolearn.py cycle
  python3 tools/autolearn.py status
"""

import argparse
import collections
import datetime
import json
import os
import random
import shutil
import subprocess
import sys

import chess
import chess.engine
import chess.pgn

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TOOLS_DIR)
sys.path.insert(0, TOOLS_DIR)
import analyze  # noqa: E402


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as fh:
        return json.load(fh)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")


def tune_string(params):
    return ",".join(f"ev_{k}={int(v)}" for k, v in sorted(params.items()))


class AutoLearn:
    def __init__(self, cfg, work_dir):
        self.cfg = cfg
        self.work = work_dir
        self.state_path = os.path.join(self.work, "state.json")
        self.current_path = os.path.join(self.work, "current.json")
        self.history_path = os.path.join(self.work, "history.jsonl")
        self.test_results = os.path.join(self.work, "tests", "results.jsonl")
        self.game_results = os.path.join(self.work, "games", "results.jsonl")
        for sub in ("games", "tests", "data", "reports", "candidates", "versions"):
            os.makedirs(os.path.join(self.work, sub), exist_ok=True)
        self.state = load_json(self.state_path, {
            "daily": {},
            "analyzed": [],
            "next_version": 1,
            "cycles": 0,
            "nnue_last_attempt": None,
            "nnue_last_position_count": 0,
        })
        self.current = load_json(self.current_path)
        if self.current is None:
            self._init_baseline()

    def log(self, msg):
        print(f"[autolearn {now_iso()}] {msg}", flush=True)

    # ----- configuration / versions -------------------------------------
    def _init_baseline(self):
        params = {k: int(v) for k, v in self.cfg["eval"]["params"].items()}
        self.current = {
            "version": 0,
            "label": "v0000-baseline",
            "kind": "baseline",
            "created": now_iso(),
            "params": params,
            "tune": tune_string(params),
            "eval_type": "Hand",
            "nnue": None,
            "parent": None,
            "metrics": None,
        }
        self._save_version(self.current)
        write_json(self.current_path, self.current)
        write_json(self.state_path, self.state)
        self.log(f"initialized baseline {self.current['label']}")

    def _save_version(self, version):
        vdir = os.path.join(self.work, "versions", version["label"])
        write_json(os.path.join(vdir, "version.json"), version)

    def _accept(self, new_current, cycle_record):
        new_current["version"] = self.state["next_version"]
        new_current["parent"] = self.current["label"]
        new_current["created"] = now_iso()
        new_current["label"] = f"v{new_current['version']:04d}-{new_current['kind']}"
        # Back up the configuration (and the replaced model, if any) first.
        prev_dir = os.path.join(self.work, "versions", self.current["label"])
        write_json(os.path.join(prev_dir, "version.json"), self.current)
        if new_current["kind"] == "nnue" and self.current.get("nnue"):
            old_model = self.current["nnue"]
            if os.path.exists(old_model):
                shutil.copy2(old_model, os.path.join(prev_dir, "nnue.backup"))
        self._save_version(new_current)
        write_json(self.current_path, new_current)
        self.current = new_current
        self.state["next_version"] += 1
        write_json(self.state_path, self.state)
        append_jsonl(self.history_path, cycle_record)
        self.log(f"ACCEPTED {new_current['label']} (parent {new_current['parent']})")

    def _reject(self, cycle_record):
        append_jsonl(self.history_path, cycle_record)
        self.log(f"REJECTED candidate: {cycle_record.get('summary')}")

    # ----- arena helper --------------------------------------------------
    def _run_arena(self, extra_args, results_file):
        before = 0
        if os.path.exists(results_file):
            with open(results_file) as fh:
                before = sum(1 for _ in fh)
        cmd = [sys.executable, os.path.join(TOOLS_DIR, "arena.py")] + extra_args
        self.log("arena: " + " ".join(cmd[2:]))
        proc = subprocess.run(cmd, cwd=REPO_DIR, text=True, capture_output=True)
        if proc.stdout.strip():
            print(proc.stdout.strip(), flush=True)
        if proc.returncode != 0:
            print(proc.stderr.strip(), file=sys.stderr, flush=True)
            raise RuntimeError(f"arena.py failed with exit {proc.returncode}")
        records = []
        with open(results_file) as fh:
            records = [json.loads(line) for line in fh if line.strip()]
        if len(records) <= before:
            raise RuntimeError("arena.py wrote no result record")
        return records[-1]

    # ----- step 1: daily games ------------------------------------------
    def play_daily_games(self, date, games_override=None, force=False):
        d = self.cfg["daily"]
        played_today = int(self.state["daily"].get(date, 0))
        if games_override is not None:
            n = games_override if force else min(games_override, max(0, d["games"] - played_today))
        else:
            if force:
                n = d["games"]
            else:
                n = max(0, d["games"] - played_today)
        n -= n % 2
        if n < 2:
            self.log(f"daily quota reached for {date} ({played_today}/{d['games']} games); skipping games")
            return None
        seed = d["seed_base"] + int(date.replace("-", "")) % 10000 + played_today
        tag = f"learn-{date}-{played_today}"
        args = [
            "--a", self.cfg["engine"],
            "--b", self.cfg["stockfish"],
            "--a-label", "Catfish",
            "--b-label", f"SF-{d['stockfish_nodes']}",
            "--a-movetime", str(d["catfish_movetime"]),
            "--b-nodes", str(d["stockfish_nodes"]),
            "--games", str(n),
            "--seed", str(seed),
            "--concurrency", str(d["concurrency"]),
            "--max-plies", str(d["max_plies"]),
            "--tag", tag,
            "--archive-dir", os.path.join(self.work, "games"),
            "--results-file", self.game_results,
        ]
        record = self._run_arena(args, self.game_results)
        self.state["daily"][date] = played_today + int(record.get("games", 0))
        write_json(self.state_path, self.state)
        self.record_match(record, "games")
        return record

    # ----- step 1b: result + position records ----------------------------
    def record_match(self, record, which):
        """Write per-game results/reasons and per-position data for a match."""
        pgn_path = record.get("pgn")
        if not pgn_path or not os.path.exists(pgn_path):
            self.log(f"warning: no PGN archived for match {record.get('match')}")
            return None
        match = record.get("match", os.path.splitext(os.path.basename(pgn_path))[0])
        out_dir = os.path.join(self.work, which)
        games_path = os.path.join(out_dir, f"games-{match}.jsonl")
        pos_path = os.path.join(out_dir, f"positions-{match}.jsonl")
        label = str(record.get("a", {}).get("label", "Catfish")).lower()
        n_games = 0
        n_pos = 0
        with open(pgn_path) as fh, \
                open(games_path, "w") as gfh, \
                open(pos_path, "w") as pfh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                n_games += 1
                headers = game.headers
                white = headers.get("White", "")
                black = headers.get("Black", "")
                cat_white = label in white.lower()
                result = headers.get("Result", "*")
                if result == "1/2-1/2":
                    score = 0.5
                elif (result == "1-0") == cat_white and result in ("1-0", "0-1"):
                    score = 1.0
                elif result in ("1-0", "0-1"):
                    score = 0.0
                else:
                    score = None
                termination = headers.get("Termination", "unknown")
                if score == 1.0:
                    outcome = "win"
                elif score == 0.0:
                    outcome = "loss"
                elif score == 0.5:
                    outcome = "draw"
                else:
                    outcome = "unknown"
                reason = {
                    "checkmate": "checkmate",
                    "time forfeit": "time forfeit",
                    "adjudicated draw": "adjudicated: ply limit reached",
                }.get(termination, termination)
                board = game.board()
                plies = 0
                for move in game.mainline_moves():
                    is_cat_turn = (board.turn == chess.WHITE) == cat_white
                    pfh.write(json.dumps({
                        "match": match,
                        "game": n_games,
                        "ply": plies,
                        "fen": board.fen(),
                        "catfish_to_move": is_cat_turn,
                        "played": board.san(move) if is_cat_turn else None,
                        "phase": analyze.phase_of(board),
                        "result_for_catfish": score,
                    }, sort_keys=True) + "\n")
                    n_pos += 1
                    board.push(move)
                    plies += 1
                gfh.write(json.dumps({
                    "match": match,
                    "game": n_games,
                    "white": white,
                    "black": black,
                    "catfish_color": "white" if cat_white else "black",
                    "result": result,
                    "score_for_catfish": score,
                    "outcome": outcome,
                    "termination": termination,
                    "reason": reason,
                    "plies": plies,
                    "opening": headers.get("Opening", ""),
                }, sort_keys=True) + "\n")
        self.log(f"recorded {n_games} games and {n_pos} positions from {match} -> {out_dir}")
        return {"match": match, "games": n_games, "positions": n_pos, "pgn": pgn_path}

    # ----- step 2: analysis ----------------------------------------------
    def analyze_new_games(self, date, nodes_override=None):
        nodes = nodes_override or self.cfg["analysis"]["stockfish_nodes"]
        pgns = sorted(p for p in os.listdir(os.path.join(self.work, "games")) if p.endswith(".pgn"))
        pending = [p for p in pgns if os.path.splitext(p)[0] not in self.state["analyzed"]]
        if not pending:
            self.log("no unanalyzed training games")
            return None
        label = self.cfg["analysis"]["engine_label"]
        engine = chess.engine.SimpleEngine.popen_uci(self.cfg["stockfish"])
        engine.configure({"Threads": self.cfg["analysis"]["threads"], "Hash": 256})
        totals = collections.Counter()
        by_phase = collections.defaultdict(collections.Counter)
        by_motif = collections.Counter()
        by_tag = collections.Counter()
        move_buckets = collections.Counter()
        game_records = []
        blunders_path = os.path.join(self.work, "data", "blunders.jsonl")
        try:
            for pgn_name in pending:
                match = os.path.splitext(pgn_name)[0]
                pgn_path = os.path.join(self.work, "games", pgn_name)
                with open(pgn_path) as fh:
                    game_no = 0
                    while True:
                        game = chess.pgn.read_game(fh)
                        if game is None:
                            break
                        game_no += 1
                        res = analyze.analyze_game(game, engine, label, nodes)
                        if res is None:
                            continue
                        findings = res["findings"]
                        for f in findings:
                            totals[f["tag"]] += 1
                            by_phase[f["phase"]][f["tag"]] += 1
                            by_motif[f["motif"]] += 1
                            by_tag[f["tag"]] += 1
                            mv = f["move_no"]
                            bucket = "moves 1-12" if mv <= 12 else ("moves 13-35" if mv <= 35 else "moves 36+")
                            move_buckets[bucket] += 1
                            f2 = dict(f)
                            f2.update({"match": match, "game": game_no})
                            append_jsonl(blunders_path, f2)
                        # game outcome from Catfish's point of view
                        white = game.headers.get("White", "")
                        cat_white = label.lower() in white.lower()
                        result = game.headers.get("Result", "*")
                        if result == "1/2-1/2":
                            score = 0.5
                        elif (result == "1-0") == cat_white and result in ("1-0", "0-1"):
                            score = 1.0
                        elif result in ("1-0", "0-1"):
                            score = 0.0
                        else:
                            score = None
                        outcome = "win" if score == 1.0 else ("loss" if score == 0.0 else ("draw" if score == 0.5 else "unknown"))
                        termination = game.headers.get("Termination", "unknown")
                        worst = max(findings, key=lambda x: x["loss"]) if findings else None
                        blunder_findings = [f for f in findings if f["tag"] == "blunder"]
                        if worst is not None:
                            failure_reason = f"{worst['motif']} ({worst['phase']}, move {worst['move_no']}, {worst['loss']} cp)"
                            if termination == "checkmate":
                                failure_reason = "checkmate after " + failure_reason
                        elif termination == "checkmate":
                            failure_reason = "outplayed to mate with no move above the error threshold"
                        elif termination == "adjudicated draw":
                            failure_reason = "unconverted: adjudicated draw at ply limit"
                        else:
                            failure_reason = "no move above the error threshold"
                        game_records.append({
                            "match": match,
                            "game": game_no,
                            "outcome": outcome,
                            "termination": termination,
                            "inaccuracies": sum(1 for f in findings if f["tag"] == "inaccuracy"),
                            "mistakes": sum(1 for f in findings if f["tag"] == "mistake"),
                            "blunders": len(blunder_findings),
                            "worst_loss_cp": worst["loss"] if worst else 0,
                            "worst_motif": worst["motif"] if worst else None,
                            "worst_phase": worst["phase"] if worst else None,
                            "failure_reason": failure_reason,
                        })
                self.state["analyzed"].append(match)
                write_json(self.state_path, self.state)
                self.log(f"analyzed {match} ({game_no} games)")
        finally:
            engine.quit()

        outcome_by_motif = collections.defaultdict(collections.Counter)
        for g in game_records:
            if g["worst_motif"]:
                outcome_by_motif[g["worst_motif"]][g["outcome"]] += 1
        report = {
            "date": date,
            "created": now_iso(),
            "nodes_per_move": nodes,
            "matches": pending,
            "games": len(game_records),
            "totals": dict(totals),
            "by_phase": {k: dict(v) for k, v in by_phase.items()},
            "by_motif": dict(by_motif),
            "move_buckets": dict(move_buckets),
            "outcome_by_worst_motif": {k: dict(v) for k, v in outcome_by_motif.items()},
            "game_results": game_records,
        }
        write_json(os.path.join(self.work, "reports", f"analysis-{date}.json"), report)
        lines = [
            f"# Catfish weakness report {date}",
            "",
            f"Games analyzed: {len(game_records)} (Stockfish {nodes} nodes/move)",
            f"Findings: {dict(totals)}",
            f"By motif: {dict(by_motif)}",
            f"By phase: { {k: dict(v) for k, v in by_phase.items()} }",
            f"When errors happen: {dict(move_buckets)}",
            "",
            "## Game outcomes and primary failure reason",
        ]
        for g in game_records:
            lines.append(f"- {g['match']} #{g['game']}: {g['outcome'].upper()} ({g['termination']}) - {g['failure_reason']}")
        with open(os.path.join(self.work, "reports", f"analysis-{date}.md"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        self.log(f"weakness report written: totals={dict(totals)} motifs={dict(by_motif)}")
        return report

    # ----- step 3: propose a parameter update ----------------------------
    def propose(self, report, rng):
        ev = self.cfg["eval"]
        params = dict(self.current["params"])
        ranges = ev["ranges"]
        groups = ev["groups"]
        motif_groups = ev["motif_groups"]
        # Pick the parameter group from the dominant observed weakness motif.
        top_motif = None
        if report:
            motifs = [(m, c) for m, c in report.get("by_motif", {}).items() if c >= ev["min_blunders_for_motif"]]
            if motifs:
                motifs.sort(key=lambda kv: (-kv[1], kv[0]))
                top_motif = motifs[0][0]
        if top_motif and top_motif in motif_groups:
            group = rng.choice(motif_groups[top_motif])
            rationale = f"dominant weakness motif '{top_motif}' -> group '{group}'"
        else:
            group = rng.choice(sorted(groups))
            rationale = f"no dominant motif in analysis -> exploring group '{group}'"
        keys = list(groups[group])
        rng.shuffle(keys)
        k = rng.randint(1, max(1, int(ev["max_changes"])))
        changed = {}
        for key in keys:
            if len(changed) >= k:
                break
            lo, hi = ranges[key]
            width = hi - lo
            step = max(1, int(round(width * ev["step_fraction"])))
            direction = rng.choice([-1, 1])
            new = params[key] + direction * step
            if new < lo or new > hi:
                new = params[key] - direction * step
            new = max(lo, min(hi, new))
            if new == params[key]:
                new = lo if params[key] == hi else hi
            changed[key] = [params[key], int(new)]
            params[key] = int(new)
        return {"params": params, "changed": changed, "group": group, "rationale": rationale}

    # ----- step 4: test candidate against previous version ---------------
    def _test_match(self, tag, seed, games, a_opts, b_opts):
        d = self.cfg["daily"]
        args = [
            "--a", self.cfg["engine"],
            "--b", self.cfg["engine"],
            "--a-label", "candidate",
            "--b-label", "current",
            "--a-movetime", str(d["catfish_movetime"]),
            "--b-movetime", str(d["catfish_movetime"]),
            "--games", str(games),
            "--seed", str(seed),
            "--concurrency", str(d["concurrency"]),
            "--max-plies", str(d["max_plies"]),
            "--tag", tag,
            "--archive-dir", os.path.join(self.work, "tests"),
            "--results-file", self.test_results,
        ]
        for o in a_opts:
            args += ["--a-opt", o]
        for o in b_opts:
            args += ["--b-opt", o]
        rec = self._run_arena(args, self.test_results)
        self.record_match(rec, "tests")
        return rec

    def test_candidate(self, label, a_opts, b_opts, games, confirm_games, seed_base):
        t = self.cfg["test"]
        s1 = self._test_match(f"test-{label}-s1", seed_base, games, a_opts, b_opts)
        result = {"stage1": s1, "stage2": None, "accepted": False}
        promising = s1["score"] > t["stage1_min_score"] and s1["los"] >= t["stage1_min_los"]
        if not promising:
            result["decision"] = (
                f"stage1 score {s1['score']:.3f} (LOS {s1['los']:.3f}) did not clear "
                f"score>{t['stage1_min_score']} and LOS>={t['stage1_min_los']}"
            )
            return result
        s2 = self._test_match(f"test-{label}-s2", seed_base + 1, confirm_games, a_opts, b_opts)
        result["stage2"] = s2
        result["accepted"] = s2["score"] > t["min_score"] and s2["los"] >= t["min_los"]
        result["decision"] = (
            f"confirm score {s2['score']:.3f} (LOS {s2['los']:.3f}); require "
            f"score>{t['min_score']} and LOS>={t['min_los']}"
        )
        return result

    def eval_cycle(self, report, date, cycle_no, opts):
        t = self.cfg["test"]
        rng = random.Random(f"{date}:{cycle_no}:{self.state['next_version']}")
        accepted = 0
        for attempt in range(opts.proposals):
            prop = self.propose(report, rng)
            if not prop["changed"]:
                continue
            cand = dict(self.current)
            cand["params"] = prop["params"]
            cand["tune"] = tune_string(prop["params"])
            cand["eval_type"] = "Hand"
            cand["nnue"] = self.current.get("nnue")
            cand["kind"] = "eval"
            a_opts = ["Book=false", f"Tune={cand['tune']}"]
            b_opts = ["Book=false", f"Tune={self.current['tune']}"]
            seed_base = t["seed_base"] + cycle_no * 10 + attempt * 2
            label = f"eval-{date}-c{cycle_no}-a{attempt}"
            self.log(f"testing eval candidate {label}: {prop['changed']} ({prop['rationale']})")
            res = self.test_candidate(label, a_opts, b_opts, opts.test_games, opts.confirm_games, seed_base)
            record = {
                "date": date,
                "cycle": cycle_no,
                "kind": "eval",
                "candidate": {
                    "label": label,
                    "changed": prop["changed"],
                    "runtime_group": prop["group"],
                    "rationale": prop["rationale"],
                    "ranges": {k: self.cfg["eval"]["ranges"][k] for k in prop["changed"]},
                },
                "parent": self.current["label"],
                "parent_params": self.current["params"],
                "proposed_params": prop["params"],
                "tests": res,
                "decision": "accepted" if res["accepted"] else "rejected",
                "summary": res.get("decision"),
                "at": now_iso(),
            }
            if res["accepted"]:
                cand["metrics"] = {
                    "stage1": res["stage1"],
                    "stage2": res["stage2"],
                    "changed": prop["changed"],
                }
                self._accept(cand, record)
                accepted += 1
            else:
                self._reject(record)
        return accepted

    # ----- step 5: NNUE candidate ----------------------------------------
    def nnue_cycle(self, date, cycle_no, opts, seed_base):
        ncfg = self.cfg["nnue"]
        if not ncfg.get("enabled", True) or opts.skip_nnue:
            return []
        pgn_glob = os.path.join(self.work, "games", "*.pgn")
        data_path = os.path.join(self.work, "data", "nnue-positions.txt")
        cmd = [
            sys.executable, os.path.join(TOOLS_DIR, "distill.py"),
            "--pgn", pgn_glob,
            "--nodes", str(opts.nnue_label_nodes or ncfg["label_nodes"]),
            "--max-per-game", str(ncfg["max_per_game"]),
            "--workers", str(ncfg["workers"]),
            "--out", data_path,
        ]
        self.log("distilling NNUE data from training games")
        proc = subprocess.run(cmd, cwd=REPO_DIR, text=True, capture_output=True)
        if proc.returncode != 0:
            self.log(f"distill failed: {proc.stderr.strip()[-400:]}")
            return []
        n_positions = sum(1 for _ in open(data_path))
        self.state["nnue_last_position_count"] = n_positions
        write_json(self.state_path, self.state)
        min_pos = opts.nnue_min_positions if opts.nnue_min_positions is not None else ncfg["min_positions"]
        if n_positions < min_pos:
            self.log(f"NNUE stage skipped: {n_positions} labelled positions < {min_pos}")
            return []
        label = f"nnue-{date}-c{cycle_no}"
        cand_nnue = os.path.join(self.work, "candidates", f"{label}.nnue")
        cand_npz = os.path.join(self.work, "candidates", f"{label}.npz")
        train_cmd = [
            sys.executable, os.path.join(TOOLS_DIR, "train.py"),
            "--data", data_path,
            "--limit", str(opts.nnue_limit or ncfg["limit"]),
            "--epochs", str(opts.nnue_epochs or ncfg["epochs"]),
            "--lr", str(ncfg["lr"]),
            "--batch", str(ncfg["batch"]),
            "--out", cand_nnue,
            "--save", cand_npz,
        ]
        self.log(f"training NNUE candidate {label} on {n_positions} positions")
        proc = subprocess.run(train_cmd, cwd=REPO_DIR, text=True, capture_output=True)
        if proc.stdout.strip():
            print(proc.stdout.strip()[-1500:], flush=True)
        if proc.returncode != 0 or not os.path.exists(cand_nnue):
            self.log(f"NNUE training failed: {proc.stderr.strip()[-400:]}")
            return []
        prev_nnue = self.current.get("nnue")
        a_opts = [f"NnueFile={cand_nnue}", "EvalType=NNUE", "Book=false"]
        if prev_nnue and os.path.exists(prev_nnue):
            b_opts = [f"NnueFile={prev_nnue}", "EvalType=NNUE", "Book=false"]
            baseline_desc = f"previous NNUE model {prev_nnue}"
        else:
            b_opts = ["EvalType=Hand", "Book=false"]
            baseline_desc = "current default engine (Hand eval)"
        self.log(f"testing NNUE candidate against {baseline_desc}")
        res = self.test_candidate(label, a_opts, b_opts, opts.test_games, opts.confirm_games, seed_base)
        record = {
            "date": date,
            "cycle": cycle_no,
            "kind": "nnue",
            "candidate": {
                "label": label,
                "positions": n_positions,
                "epochs": opts.nnue_epochs or ncfg["epochs"],
                "limit": opts.nnue_limit or ncfg["limit"],
                "model": cand_nnue,
                "baseline": baseline_desc,
            },
            "parent": self.current["label"],
            "tests": res,
            "decision": "accepted" if res["accepted"] else "rejected",
            "summary": res.get("decision"),
            "at": now_iso(),
        }
        if res["accepted"]:
            install_path = ncfg["install_path"]
            os.makedirs(os.path.dirname(os.path.abspath(install_path)), exist_ok=True)
            tmp = install_path + ".tmp"
            shutil.copy2(cand_nnue, tmp)
            os.replace(tmp, install_path)
            cand = dict(self.current)
            cand["kind"] = "nnue"
            cand["eval_type"] = "NNUE"
            cand["nnue"] = install_path
            cand["params"] = dict(self.current["params"])
            cand["tune"] = self.current["tune"]
            cand["metrics"] = {
                "stage1": res["stage1"],
                "stage2": res["stage2"],
                "candidate_model": cand_nnue,
                "replaces": prev_nnue,
            }
            self._accept(cand, record)
            return [record]
        self._reject(record)
        return [record]

    # ----- full cycle ----------------------------------------------------
    def cycle(self, opts):
        date = opts.date or datetime.date.today().isoformat()
        cycle_no = self.state["cycles"]
        self.state["cycles"] = cycle_no + 1
        write_json(self.state_path, self.state)
        self.log(f"cycle {cycle_no} for {date}; active version {self.current['label']}")
        game_rec = self.play_daily_games(date, opts.games, opts.force_daily)
        report = self.analyze_new_games(date, opts.analyze_nodes)
        if report is None:
            # Nothing new to analyze: reuse the latest report for weakness-guided proposals.
            latest = sorted(f for f in os.listdir(os.path.join(self.work, "reports")) if f.startswith("analysis-") and f.endswith(".json"))
            report = load_json(os.path.join(self.work, "reports", latest[-1])) if latest else None
        accepted_eval = self.eval_cycle(report, date, cycle_no, opts)
        seed_base = self.cfg["test"]["seed_base"] + cycle_no * 100
        nnue_recs = self.nnue_cycle(date, cycle_no, opts, seed_base + 50)
        return {
            "date": date,
            "cycle": cycle_no,
            "games": game_rec,
            "accepted_eval": accepted_eval,
            "accepted_nnue": sum(1 for r in nnue_recs if r["decision"] == "accepted"),
            "active": self.current["label"],
        }

    def status(self):
        print(json.dumps({
            "active": self.current,
            "state": self.state,
            "history_tail": [],
        }, indent=2, sort_keys=True))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(TOOLS_DIR, "autolearn.json"))
    ap.add_argument("--work-dir", default=None, help="override cfg work_dir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cycle", help="run one autonomous learning cycle")
    c.add_argument("--date", default=None)
    c.add_argument("--games", type=int, default=None, help="override the day's game count")
    c.add_argument("--force-daily", action="store_true", help="ignore the daily quota state")
    c.add_argument("--analyze-nodes", type=int, default=None)
    c.add_argument("--test-games", type=int, default=None)
    c.add_argument("--confirm-games", type=int, default=None)
    c.add_argument("--proposals", type=int, default=None)
    c.add_argument("--skip-nnue", action="store_true")
    c.add_argument("--nnue-min-positions", type=int, default=None)
    c.add_argument("--nnue-epochs", type=int, default=None)
    c.add_argument("--nnue-limit", type=int, default=None)
    c.add_argument("--nnue-label-nodes", type=int, default=None)
    sub.add_parser("status", help="print active version and state")
    sub.add_parser("init", help="create baseline state only")
    return ap


def main():
    args = build_parser().parse_args()
    with open(args.config) as fh:
        cfg = json.load(fh)
    work = args.work_dir or cfg.get("work_dir", "training")
    if not os.path.isabs(work):
        work = os.path.join(REPO_DIR, work)
    al = AutoLearn(cfg, work)
    if args.cmd == "init":
        al.status()
        return 0
    if args.cmd == "status":
        al.status()
        return 0
    # apply CLI overrides
    args.test_games = args.test_games or cfg["test"]["games"]
    args.confirm_games = args.confirm_games or cfg["test"]["confirm_games"]
    args.proposals = args.proposals if args.proposals is not None else cfg["eval"]["proposals_per_cycle"]
    out = al.cycle(args)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
