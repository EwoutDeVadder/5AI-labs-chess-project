import time
import math

import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility


# Improved version of minmax_agent.
#
# - negamax with alpha-beta pruning
# - move ordering (promotions + MVV-LVA)
# - quiescence search + check extension
# - iterative deepening with time management


# Raised when the time is up in the middle of a search.
class SearchTimeout(Exception):
    pass


class NegamaxAgent(Agent):

    name = "5AIChessAgent_Negamax"
    author = "UAntwerp"

    TIME_CHECK_INTERVAL = 1024
    MAX_QUIESCENCE_PLY = 16
    DEFAULT_MOVES_TO_GO = 30
    TIME_OVERHEAD = 0.05

    # Set up the agent and the search parameters.
    #
    # utility: evaluation function of the board
    # time_limit_move: max time per move in seconds
    def __init__(self, utility: Utility, time_limit_move: float):
        super().__init__(utility, time_limit_move)

        self.max_depth = 64
        self.mate_value = getattr(utility, "MATE", 100000)
        self.verbose = True

        self.nodes = 0
        self.deadline = 0.0

    # Calculate how many seconds we can spend on this move.
    #
    # board: current board
    # constraints: UCI time info (movetime, wtime, btime, winc, binc, movestogo)
    def time_budget(self, board: Board, constraints: dict[str, int]) -> float:
        if "movetime" in constraints:
            return max(constraints["movetime"] / 1000 - self.TIME_OVERHEAD, 0.01)

        if board.turn == chess.WHITE:
            time_key = "wtime"
            inc_key = "winc"
        else:
            time_key = "btime"
            inc_key = "binc"

        if time_key not in constraints:
            return self.time_limit_move

        time_left = constraints[time_key] / 1000
        increment = constraints.get(inc_key, 0) / 1000
        moves_to_go = constraints.get("movestogo") or self.DEFAULT_MOVES_TO_GO

        budget = time_left / moves_to_go + 0.8 * increment
        budget = min(budget, time_left / 2, self.time_limit_move)

        return max(budget - self.TIME_OVERHEAD, 0.01)

    # Count a node and stop the search if the deadline has passed.
    def check_time(self):
        self.nodes += 1

        if self.nodes % self.TIME_CHECK_INTERVAL == 0 and time.time() > self.deadline:
            raise SearchTimeout()

    # Find the best move with iterative deepening (depth 1, 2, 3, ... until time is up).
    #
    # board: current board
    # constraints: UCI time info
    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        start_time = time.time()
        budget = self.time_budget(board, constraints)
        self.deadline = start_time + budget
        self.nodes = 0

        # root moves are chosen once per move (can be expensive, e.g. a model)
        root = self.root_moves(board)
        best_move = root[0]

        if len(root) == 1:
            return best_move

        max_depth = constraints.get("depth", self.max_depth)

        for depth in range(1, max_depth + 1):
            # search on a copy, after a timeout the board is in the middle of a search
            search_board = board.copy()

            try:
                move, value = self.search_root(search_board, depth, best_move, root)
            except SearchTimeout:
                break

            best_move = move
            elapsed = time.time() - start_time

            if self.verbose:
                print(f"info depth {depth} score cp {int(value)} nodes {self.nodes} "
                      f"time {int(elapsed * 1000)} pv {best_move}", flush=True)

            # mate found
            if abs(value) >= self.mate_value - 1000:
                break

            # next depth takes much longer, won't finish anyway
            if elapsed > budget / 2:
                break

        return best_move

    # Moves to search at the root. Subclasses can override this,
    # e.g. to only search the best moves of a deep learning model.
    #
    # board: current board
    def root_moves(self, board: Board) -> list[Move]:
        return self.order_moves(board)

    # Search the root on a fixed depth, best move of previous depth first.
    #
    # board: board to search on
    # depth: search depth
    # previous_best: best move of the previous depth
    # root: moves to search (from root_moves)
    def search_root(self, board: Board, depth: int, previous_best: Move, root: list[Move]) -> tuple[Move, float]:
        moves = list(root)

        if previous_best in moves:
            moves.remove(previous_best)
            moves.insert(0, previous_best)

        alpha = -math.inf
        beta = math.inf
        best_move = moves[0]
        best_value = -math.inf

        for move in moves:
            board.push(move)
            value = -self.negamax(board, depth - 1, -beta, -alpha)
            board.pop()

            if value > best_value:
                best_value = value
                best_move = move

            alpha = max(alpha, value)

        return best_move, best_value

    # Static evaluation from the side to move (utility is always from white).
    #
    # board: board to evaluate
    def evaluate(self, board: Board) -> float:
        if board.turn == chess.WHITE:
            sign = 1
        else:
            sign = -1

        if hasattr(self.utility, "static_value"):
            return sign * self.utility.static_value(board)

        return sign * self.utility.board_value(board, 0)

    # Check for a draw by the rules (stalemate is handled in the search).
    #
    # board: current board
    def is_draw(self, board: Board) -> bool:
        return board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3)

    # Negamax with alpha-beta, score from the side to move (high = good).
    #
    # board: current board
    # depth: remaining depth
    # alpha: lower bound
    # beta: upper bound
    def negamax(self, board: Board, depth: int, alpha: float, beta: float) -> float:
        self.check_time()

        if self.is_draw(board):
            return 0

        in_check = board.is_check()

        # check extension
        if in_check:
            depth += 1

        if depth <= 0:
            return self.quiescence(board, alpha, beta, 0)

        moves = self.order_moves(board)

        # no moves: mate or stalemate (+ depth so the fastest mate is chosen)
        if not moves:
            if in_check:
                return -(self.mate_value + depth)
            return 0

        best_value = -math.inf

        for move in moves:
            board.push(move)
            value = -self.negamax(board, depth - 1, -beta, -alpha)
            board.pop()

            best_value = max(best_value, value)
            alpha = max(alpha, value)

            if alpha >= beta:
                break

        return best_value

    # Keep searching captures and promotions until the position is quiet (horizon effect).
    #
    # board: current board
    # alpha: lower bound
    # beta: upper bound
    # qply: depth inside quiescence
    def quiescence(self, board: Board, alpha: float, beta: float, qply: int) -> float:
        self.check_time()

        if board.is_check():
            # in check: look at all escapes, no stand pat
            moves = self.order_moves(board)

            if not moves:
                return -self.mate_value

            if qply >= self.MAX_QUIESCENCE_PLY:
                return self.evaluate(board)

            best_value = -math.inf
        else:
            # stand pat: not capturing is also allowed
            stand_pat = self.evaluate(board)

            if stand_pat >= beta:
                return stand_pat

            if qply >= self.MAX_QUIESCENCE_PLY:
                return stand_pat

            alpha = max(alpha, stand_pat)
            best_value = stand_pat

            noisy = [m for m in board.legal_moves if m.promotion or board.is_capture(m)]
            moves = self.order_moves(board, noisy)

        for move in moves:
            board.push(move)
            value = -self.quiescence(board, -beta, -alpha, qply + 1)
            board.pop()

            best_value = max(best_value, value)
            alpha = max(alpha, value)

            if alpha >= beta:
                break

        return best_value

    # Sort moves best first: promotions, captures (MVV-LVA), quiet moves.
    #
    # board: current board
    # moves: moves to sort (all legal moves if None)
    def order_moves(self, board: Board, moves=None) -> list[Move]:
        if moves is None:
            moves = board.legal_moves

        # Score of a move, higher = try first.
        def move_score(move: Move) -> int:
            score = 0

            if board.is_capture(move):
                if board.is_en_passant(move):
                    victim = chess.PAWN
                else:
                    victim = board.piece_type_at(move.to_square)

                attacker = board.piece_type_at(move.from_square)
                score += 10 * victim - attacker

            if move.promotion:
                score += 10 * move.promotion

            return score

        return sorted(moves, key=move_score, reverse=True)
