"""SGF parsing and handicap normalisation for the AI CUP 2026 Go data.

Raw records look like ``(;SZ[19]HD[n];B[pd];W[pq];...)``. For HD in 2..9 the
handicap stones are not recorded and the B/W labels of the moves are inverted
(the stronger player, who really plays white, is labelled B). ``parse_game``
returns the raw labels; ``normalize`` fixes them so that colours are real and
the handicap stones are placed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SIZE = 19
Point = tuple[int, int]  # (x, y), 0-based, origin top-left, as in SGF

# Standard handicap points in SGF coordinates (from the official Q&A).
_H4 = ["pd", "dp", "dd", "pp"]
_H6 = _H4 + ["dj", "pj"]
_H8 = _H6 + ["jd", "jp"]
_HANDICAP_SGF = {
    2: ["pd", "dp"],
    3: ["pd", "dp", "dd"],
    4: _H4,
    5: _H4 + ["jj"],
    6: _H6,
    7: _H6 + ["jj"],
    8: _H8,
    9: _H8 + ["jj"],
}

_MOVE_RE = re.compile(r";([BW])\[([a-z]{0,2})\]")
_HD_RE = re.compile(r"HD\[(\d+)\]")


def to_point(coord: str) -> Point | None:
    """SGF coordinate -> (x, y); empty string or 'tt' is a pass (None)."""
    if len(coord) != 2 or coord == "tt":
        return None
    return ord(coord[0]) - 97, ord(coord[1]) - 97


HANDICAP_POINTS: dict[int, list[Point]] = {
    n: [to_point(c) for c in cs] for n, cs in _HANDICAP_SGF.items()
}


@dataclass
class Game:
    hd: int
    moves: list[tuple[str, Point | None]]  # (colour, point); point None = pass
    handicap_stones: list[Point] = field(default_factory=list)
    normalized: bool = False

    @property
    def inverted(self) -> bool:
        """True when the raw B/W labels are swapped relative to reality."""
        return self.hd >= 2


def parse_game(sgf: str) -> Game:
    """Parse a raw record; colours are exactly as written in the file."""
    m = _HD_RE.search(sgf)
    hd = int(m.group(1)) if m else 0
    moves = [(c, to_point(p)) for c, p in _MOVE_RE.findall(sgf)]
    return Game(hd=hd, moves=moves)


def normalize(game: Game) -> Game:
    """Return a game with real colours and the handicap stones filled in."""
    if game.normalized:
        return game
    if game.hd >= 2:
        swap = {"B": "W", "W": "B"}
        moves = [(swap[c], p) for c, p in game.moves]
        stones = list(HANDICAP_POINTS[game.hd])
    else:
        moves = list(game.moves)
        stones = []
    return Game(hd=game.hd, moves=moves, handicap_stones=stones, normalized=True)


def real_colour(raw_colour: str, hd: int, column_is_inverted: bool = False) -> str:
    """Map the CSV ``color`` value to the player's real colour.

    ``column_is_inverted`` says whether the CSV column follows the (inverted)
    SGF labels in handicap games. The official Q&A leaves this open; the
    training data says it does not: for HD>=2, P(color=B) is 0.59-0.77 for
    ranks D..5D and 0.28 for 6D, i.e. weak players are black (receive stones)
    and 6D players are white, which only fits real colours.
    """
    if hd >= 2 and column_is_inverted:
        return "W" if raw_colour == "B" else "B"
    return raw_colour


class IllegalMove(ValueError):
    pass


class Board:
    """Minimal Go board with captures (no ko / suicide checks)."""

    def __init__(self, size: int = SIZE):
        self.size = size
        self.grid = [[0] * size for _ in range(size)]  # 0 empty, 1 B, -1 W

    def _neighbours(self, x: int, y: int):
        if x > 0:
            yield x - 1, y
        if x < self.size - 1:
            yield x + 1, y
        if y > 0:
            yield x, y - 1
        if y < self.size - 1:
            yield x, y + 1

    def _group(self, x: int, y: int):
        colour = self.grid[y][x]
        stack, seen, libs = [(x, y)], {(x, y)}, set()
        while stack:
            cx, cy = stack.pop()
            for nx, ny in self._neighbours(cx, cy):
                v = self.grid[ny][nx]
                if v == 0:
                    libs.add((nx, ny))
                elif v == colour and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    stack.append((nx, ny))
        return seen, libs

    def put(self, colour: str, point: Point) -> int:
        """Place a stone, remove captured groups, return the capture count."""
        x, y = point
        if not (0 <= x < self.size and 0 <= y < self.size):
            raise IllegalMove(f"off board: {point}")
        if self.grid[y][x] != 0:
            raise IllegalMove(f"occupied: {point}")
        me = 1 if colour == "B" else -1
        self.grid[y][x] = me
        captured = 0
        for nx, ny in self._neighbours(x, y):
            if self.grid[ny][nx] == -me:
                group, libs = self._group(nx, ny)
                if not libs:
                    for gx, gy in group:
                        self.grid[gy][gx] = 0
                    captured += len(group)
        return captured


def replay(game: Game):
    """Yield ``(colour, point, board)`` after every move of a normalised game."""
    game = normalize(game)
    board = Board()
    for p in game.handicap_stones:
        board.put("B", p)
    for colour, point in game.moves:
        if point is not None:
            board.put(colour, point)
        yield colour, point, board
