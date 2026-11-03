"""EDA of the training set: one summary row per game -> data/train/summary.parquet."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.sgf import parse_game  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train" / "training"
ORDER = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]


def summarise(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"player_id": str, "game_id": str})
    rows = []
    for sgf in df["sgf_content"]:
        g = parse_game(sgf)
        mv = g.moves
        n_pass = sum(p is None for _, p in mv)
        first = mv[0][0] if mv else ""
        alt = sum(1 for a, b in zip(mv, mv[1:]) if a[0] == b[0])  # same colour twice in a row
        rows.append((g.hd, len(mv), n_pass, first, alt, len(sgf)))
    out = df.drop(columns="sgf_content").copy()
    out[["hd", "n_moves", "n_pass", "first_raw", "same_colour_runs", "sgf_len"]] = pd.DataFrame(rows, index=out.index)
    return out


def main():
    parts = [summarise(TRAIN / f"train_{r}.csv") for r in ORDER]
    s = pd.concat(parts, ignore_index=True)
    s.to_parquet(ROOT / "data" / "train" / "summary.parquet")
    pd.set_option("display.width", 200)
    print("rows", len(s), "unique game_id", s.game_id.nunique(), "unique player_id", s.player_id.nunique())

    g = s.groupby("rank", sort=False)
    print("\n== per rank ==")
    t = pd.DataFrame({
        "games": g.size(),
        "players": g.player_id.nunique(),
        "games/player_mean": g.size() / g.player_id.nunique(),
        "moves_mean": g.n_moves.mean(),
        "moves_med": g.n_moves.median(),
        "pass_rate": g.n_pass.apply(lambda x: (x > 0).mean()),
        "P(color=B)": g.color.apply(lambda x: (x == "B").mean()),
    }).reindex(ORDER)
    print(t.round(2))

    print("\n== games per player (distribution) ==")
    gp = s.groupby("player_id").size()
    print(gp.describe().round(1))
    print("player in >1 rank:", (s.groupby("player_id")["rank"].nunique() > 1).sum())

    print("\n== HD distribution by rank (%) ==")
    print((pd.crosstab(s["rank"], s.hd, normalize="index") * 100).reindex(ORDER).round(1))

    print("\n== first raw move colour by HD ==")
    print(pd.crosstab(s.hd, s.first_raw))

    print("\n== moves by HD ==")
    print(s.groupby("hd").n_moves.describe().round(1))

    print("\n== same-colour consecutive runs by HD (mean) ==")
    print(s.groupby("hd").same_colour_runs.mean().round(3))

    print("\n== duplicate checks ==")
    print("dup game_id:", s.game_id.duplicated().sum())
    print("games with 0 moves:", (s.n_moves == 0).sum(), " <20 moves:", (s.n_moves < 20).sum())

    print("\n== games per player: how many games does each player have (top/bottom) ==")
    print(gp.value_counts().sort_index().head(10))


if __name__ == "__main__":
    main()
