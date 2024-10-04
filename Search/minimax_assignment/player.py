import math
import time
from fishing_game_core.game_tree import Node
from fishing_game_core.player_utils import PlayerController
from fishing_game_core.shared import ACTION_TO_STR

class PlayerControllerMinimax(PlayerController):
    def __init__(self):
        super(PlayerControllerMinimax, self).__init__()

    def player_loop(self):
        first_msg = self.receiver()
        while True:
            msg = self.receiver()
            node = Node(message=msg, player=0)
            best_move = self.search_best_next_move(initial_tree_node=node)
            self.sender({"action": best_move, "search_time": None})

    def search_best_next_move(self, initial_tree_node):
        init_time = time.time()
        starting_depth = 1
        visited = {}
        best_move = None

        # iterative_deepening
        while True:
            try:
                best_move = self.evaluation(initial_tree_node, starting_depth, -math.inf, math.inf, init_time, visited)
                starting_depth += 1
            except TimeoutError:
                break

        return ACTION_TO_STR[best_move]

    def distance(self, pos1, pos2, obstacle_pos):
        dx = min(abs(pos1[0] - pos2[0]), 20 - abs(pos1[0] - pos2[0]))
        dy = abs(pos1[1] - pos2[1])

        if self.is_blocked(pos1, pos2, obstacle_pos):
            return float('inf')

        return (dx ** 2 + dy ** 2) ** 0.5

    def is_blocked(self, start, end, obstacle):
        if start[1] < obstacle[1] < end[1] or end[1] < obstacle[1] < start[1]:
            if abs(obstacle[0] - start[0]) <= 1 or abs(obstacle[0] - end[0]) <= 1:
                return True
        return False

    def heuristic(self, node):
        green_score, red_score = node.state.get_player_scores()
        score_difference = green_score - red_score

        potential_score = self.calculate_potential_score(node)

        return 10 * score_difference + potential_score

    def calculate_potential_score(self, node):
        potential = 0
        score = 0
        nearest_distance = math.inf
        for i in node.state.fish_positions:
            distance = self.distance(node.state.hook_positions[0], node.state.fish_positions[i],
                                     node.state.hook_positions[1])
            if distance == 0:
                potential = potential + node.state.fish_scores[i]
            elif node.state.fish_scores[i] > 0 and distance < nearest_distance:
                nearest_distance = distance
                score = node.state.fish_scores[i]
        potential = potential + score / nearest_distance / 2
        return potential



    def sort_children(self, children):
        return sorted(children, key=self.heuristic, reverse=True)

    def encode(self, node):
        state = node.state
        hash_key = ""
        for (idx, fp), (_, fs) in zip(state.fish_positions.items(), state.fish_scores.items()):
            hash_key = hash_key + str(idx) + ":" + str(fp) + "," + str(fs) + ";"
        return (str(state.hook_positions) + ";" + hash_key).replace(" ", "")

    def minimax(self, node, depth, alpha, beta, init_time, visited):
        if time.time() - init_time > 0.056:
            raise TimeoutError

        key = self.encode(node)
        if key in visited and depth <= visited[key][0]:
            return visited[key][1]

        children = self.sort_children(node.compute_and_get_children())
        if depth == 0 or len(children) == 0:
            edge_eval = self.heuristic(node)
        elif node.state.get_player() == 0:
            edge_eval = -math.inf
            for child in children:
                eval = self.minimax(child, depth - 1, alpha, beta, init_time, visited)
                edge_eval = max(edge_eval, eval)
                alpha = max(alpha, edge_eval)
                if beta <= alpha:
                    break
        else:
            edge_eval = math.inf
            for child in children:
                eval = self.minimax(child, depth - 1, alpha, beta, init_time, visited)
                edge_eval = min(edge_eval, eval)
                beta = min(beta, edge_eval)
                if beta <= alpha:
                    break

        visited[key] = [depth, edge_eval]
        return edge_eval

    def evaluation(self, init_node, depth, alpha, beta, init_time, visited):
        max_eval = -math.inf
        best_move = None
        for node in init_node.compute_and_get_children():
            eval = self.minimax(node, depth - 1, alpha, beta, init_time, visited)
            if eval > max_eval:
                max_eval = eval
                best_move = node.move
        return best_move
