import math
from fishing_game_core.game_tree import Node
from fishing_game_core.player_utils import PlayerController
from fishing_game_core.shared import ACTION_TO_STR

class PlayerControllerMinimax(PlayerController):

    def __init__(self):
        super(PlayerControllerMinimax, self).__init__()
        self.max_depth = 5
        self.turn_count = 0

    def player_loop(self):
        """
        Main loop for the minimax next move search.
        """
        first_msg = self.receiver()
        model = self.initialize_model(initial_data=first_msg)

        while True:
            msg = self.receiver()
            node = Node(message=msg, player=0)
            self.turn_count += 1
            best_move = self.search_best_next_move(model=model, initial_tree_node=node)
            self.sender({"action": best_move, "search_time": None})
            print(best_move)
            if msg["game_over"]:
                return

    def initialize_model(self, initial_data):
        """
        Initialize your minimax model
        """
        return initial_data

    def search_best_next_move(self, model, initial_tree_node):
        """
        Use minimax with alpha-beta pruning to find the best move
        """
        best_value = -math.inf
        best_move = None
        alpha = -math.inf
        beta = math.inf

        for depth in range(1, self.max_depth + 1):
            best_value = -math.inf
            alpha = -math.inf
            beta = math.inf

            children = initial_tree_node.compute_and_get_children()
            children.sort(key=lambda child: self.evaluate_node(child), reverse=True)

            for child in children:
                value = self.minimax(child, depth - 1, alpha, beta, False)
                if value > best_value:
                    best_value = value
                    best_move = child.move
                alpha = max(alpha, value)

        return ACTION_TO_STR[best_move]

    def minimax(self, node, depth, alpha, beta, maximizing_player):
        """
        Optimized Minimax with Alpha-Beta Pruning
        """
        if depth == 0:
            return self.evaluate_node(node)

        if maximizing_player:
            max_eval = -math.inf
            children = node.compute_and_get_children()
            children.sort(key=lambda child: self.evaluate_node(child), reverse=True)  # 启发式排序

            for child in children:
                eval = self.minimax(child, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:  # β剪枝
                    break  # 剪枝，停止进一步计算
            return max_eval
        else:
            min_eval = math.inf
            children = node.compute_and_get_children()
            children.sort(key=lambda child: self.evaluate_node(child))  # 启发式排序

            for child in children:
                eval = self.minimax(child, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:  # α剪枝
                    break  # 剪枝，停止进一步计算
            return min_eval

    def evaluate_node(self, node):
        green_score, red_score = node.state.get_player_scores()
        fish_positions = node.state.get_fish_positions()
        fish_scores = node.state.get_fish_scores()
        hook_positions = node.state.get_hook_positions()
        #
        green_pos = hook_positions[0]
        red_pos = hook_positions[1]
        #
        green_potential = 0
        red_potential = 0
        # green_area_control = 0
        # red_area_control = 0
        #
        for fish_id, fish_pos in fish_positions.items():
            fish_value = fish_scores[fish_id]
            green_dist = self.distance(green_pos, fish_pos, red_pos)
            red_dist = self.distance(red_pos, fish_pos, green_pos)

            if fish_value > 0:
                green_potential += (fish_value / (green_dist + 1)) * 3
                red_potential += fish_value / (red_dist + 1)
            else:
                green_potential -= (abs(fish_value) / (green_dist + 1)) * 2
                red_potential -= (abs(fish_value) / (red_dist + 1)) * 2
        #
        #     if green_dist < red_dist:
        #         green_area_control += fish_value if fish_value > 0 else 0
        #     elif red_dist < green_dist:
        #         red_area_control += fish_value if fish_value > 0 else 0
        #
        # blocking_factor = self.calculate_blocking_factor(green_pos, red_pos, fish_positions, fish_scores)
        #
        # nearest_negative_fish_distance = self.nearest_negative_fish_distance(green_pos, fish_positions, fish_scores, red_pos)
        #
        # evaluation = 1.5 * (green_score - red_score) + \
        #              0.6 * (green_potential - red_potential) + \
        #              0.15 * (green_area_control - red_area_control) + \
        #              0.5 * blocking_factor + \
        #              0.1 * nearest_negative_fish_distance

        return (green_score - red_score) + (green_potential - red_potential)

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

    def calculate_blocking_factor(self, green_pos, red_pos, fish_positions, fish_scores):
        blocking_factor = 0
        for fish_id, fish_pos in fish_positions.items():
            if self.is_blocking(green_pos, red_pos, fish_pos):
                blocking_factor += fish_scores[fish_id] if fish_scores[fish_id] > 0 else 0  # 只考虑正值鱼的阻挡
        return blocking_factor

    def is_blocking(self, green_pos, red_pos, fish_pos):
        green_to_fish = self.distance(green_pos, fish_pos, red_pos)
        red_to_fish = self.distance(red_pos, fish_pos, green_pos)

        if green_to_fish < red_to_fish:
            if self.is_between(green_pos, red_pos, fish_pos):
                return True
        return False

    def is_between(self, pos, start, end):
        dx1 = (pos[0] - start[0]) % 20
        dx2 = (end[0] - start[0]) % 20
        dy1 = pos[1] - start[1]
        dy2 = end[1] - start[1]

        if dx1 <= dx2 or dx1 >= 20 - dx2:
            if (dy1 >= 0 and dy1 <= dy2) or (dy1 <= 0 and dy1 >= dy2):
                return True
        return False

    def nearest_negative_fish_distance(self, pos, fish_positions, fish_scores, obstacle_pos):
        min_distance = float('inf')
        for fish_id, fish_pos in fish_positions.items():
            if fish_scores[fish_id] < 0:
                distance = self.distance(pos, fish_pos, obstacle_pos)
                min_distance = min(min_distance, distance)
        return min_distance if min_distance != float('inf') else 0
