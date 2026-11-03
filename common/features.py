"""Per-(game, player) features for both competitions.

``extract(sgf, color)`` looks at the side the CSV ``color`` column names and
returns scalar features plus two 19x19 heat-maps of that player's own moves.
Colours are the real ones (see ``common.sgf``): ``color`` is taken as real for
every HD, which is inferred from the data and not confirmed by the organisers
(``COLOR_COLUMN_INVERTED`` flips it if the official answer says otherwise).
"""
from __future__ import annotations

import numpy as np

from .sgf import SIZE, Board, normalize, parse_game, real_colour

COLOR_COLUMN_INVERTED = False
OPEN_OWN_MOVES = 20  # own moves counted in the opening heat-map
OPEN_TOKENS = 10  # own opening moves kept as raw point indices
PHASES = ((0, 30), (30, 80), (80, 10_000))  # by index of the player's own move
N_LINES = 10

SCALAR_NAMES: list[str] = (
    ["hd", "is_black", "n_total", "n_own", "last_is_own", "len_parity"]
    + [f"line{i}" for i in range(1, N_LINES + 1)]
    + [f"ph{p}_line12" for p in range(len(PHASES))]
    + [f"ph{p}_line34" for p in range(len(PHASES))]
    + ["resp_mean", "resp_le2", "resp_le4", "resp_ge10", "own_step_mean", "own_step_ge10",
       "cx_mean", "cy_mean", "r_mean", "r_std"]
    + ["cap_own", "cap_opp", "cap_max", "first_cap_idx", "self_atari", "atari_made",
       "stones_own_end", "stones_opp_end", "stones_own_100", "stones_opp_100"]
)


def _line(x: int, y: int) -> int:
    return min(x, y, SIZE - 1 - x, SIZE - 1 - y)  # 0 = edge line


def extract(sgf: str, color: str):
    """-> (scalars float32[len(SCALAR_NAMES)], heat_all uint8[361], heat_open uint8[361], opening int16[10])."""
    raw = parse_game(sgf)
    own = real_colour(color, raw.hd, COLOR_COLUMN_INVERTED)
    game = normalize(raw)
    moves = game.moves

    board = Board()
    for p in game.handicap_stones:
        board.put("B", p)

    heat_all = np.zeros(SIZE * SIZE, np.uint8)
    heat_open = np.zeros(SIZE * SIZE, np.uint8)
    opening = np.full(OPEN_TOKENS, -1, np.int16)

    line_cnt = np.zeros(N_LINES)
    ph_n = np.zeros(len(PHASES))
    ph_12 = np.zeros(len(PHASES))
    ph_34 = np.zeros(len(PHASES))
    resp: list[int] = []
    steps: list[int] = []
    xs: list[int] = []
    ys: list[int] = []
    cap_own = cap_opp = cap_max = 0
    first_cap = -1
    self_atari = atari_made = 0
    n_own = 0
    prev_opp = None
    prev_own = None
    stones = {"B": len(game.handicap_stones), "W": 0}
    s100 = None

    for idx, (colour, pt) in enumerate(moves):
        mine = colour == own
        if pt is None:
            continue
        x, y = pt
        c = board.put(colour, pt)
        other = "W" if colour == "B" else "B"
        stones[colour] += 1
        if c:
            stones[other] -= c
        if mine:
            if c:
                cap_own += c
                cap_max = max(cap_max, c)
                if first_cap < 0:
                    first_cap = n_own
            ln = _line(x, y)
            line_cnt[min(ln, N_LINES - 1)] += 1
            for p, (lo, hi) in enumerate(PHASES):
                if lo <= n_own < hi:
                    ph_n[p] += 1
                    ph_12[p] += ln <= 1
                    ph_34[p] += 2 <= ln <= 3
                    break
            heat_all[y * SIZE + x] = min(255, heat_all[y * SIZE + x] + 1)
            if n_own < OPEN_OWN_MOVES:
                heat_open[y * SIZE + x] = 1
            if n_own < OPEN_TOKENS:
                opening[n_own] = y * SIZE + x
            if prev_opp is not None:
                resp.append(max(abs(x - prev_opp[0]), abs(y - prev_opp[1])))
            if prev_own is not None:
                steps.append(max(abs(x - prev_own[0]), abs(y - prev_own[1])))
            xs.append(x)
            ys.append(y)
            prev_own = pt
            n_own += 1
            # does my stone sit in atari / put an enemy group in atari?
            _, libs = board._group(x, y)
            if len(libs) == 1:
                self_atari += 1
            seen: set = set()
            for nx, ny in board._neighbours(x, y):
                if board.grid[ny][nx] == (-1 if own == "B" else 1) and (nx, ny) not in seen:
                    grp, glibs = board._group(nx, ny)
                    seen |= grp
                    if len(glibs) == 1:
                        atari_made += 1
        else:
            if c:
                cap_opp += c
            prev_opp = pt
        if idx == 99:
            s100 = dict(stones)

    s100 = s100 or stones
    r = np.hypot(np.array(xs) - 9, np.array(ys) - 9) if xs else np.zeros(1)
    resp_a = np.array(resp) if resp else np.zeros(1)
    step_a = np.array(steps) if steps else np.zeros(1)
    n_tot = len(moves)
    last_is_own = float(bool(moves) and moves[-1][0] == own)
    total_own = max(n_own, 1)
    ph = np.maximum(ph_n, 1)

    vals = (
        [raw.hd, own == "B", n_tot, n_own, last_is_own, n_tot % 2]
        + list(line_cnt / total_own)
        + list(ph_12 / ph)
        + list(ph_34 / ph)
        + [resp_a.mean(), (resp_a <= 2).mean(), (resp_a <= 4).mean(), (resp_a >= 10).mean(),
           step_a.mean(), (step_a >= 10).mean(),
           np.mean(xs) if xs else 9.0, np.mean(ys) if ys else 9.0, r.mean(), r.std()]
        + [cap_own, cap_opp, cap_max, first_cap, self_atari, atari_made,
           stones[own], stones["W" if own == "B" else "B"],
           s100[own], s100["W" if own == "B" else "B"]]
    )
    assert len(vals) == len(SCALAR_NAMES), (len(vals), len(SCALAR_NAMES))
    return np.asarray(vals, np.float32), heat_all, heat_open, opening
