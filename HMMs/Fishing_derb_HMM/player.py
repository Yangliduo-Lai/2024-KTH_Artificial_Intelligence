#!/usr/bin/env python3

from player_controller_hmm import PlayerControllerHMMAbstract
from constants import *
import random
import math

class PlayerControllerHMM(PlayerControllerHMMAbstract):
    def init_parameters(self):
        self.n_fish = N_FISH    # 70
        self.n_species = N_SPECIES  # 7
        self.n_observations = N_EMISSIONS   # 8

        # initial state matrix
        self.pi = [1/self.n_species] * self.n_species
        # state transition matrix
        self.A = [[1/self.n_species for _ in range(self.n_species)] for _ in range(self.n_species)]
        # observation probability matrix
        self.B = [[1/self.n_observations for _ in range(self.n_observations)] for _ in range(self.n_species)]

        self.fish_observations = [[] for _ in range(self.n_fish)]
        self.known_types = [-1] * self.n_fish

        self.guesses_made = 0
        self.correct_guesses = 0

        self.log_A = [[math.log(p) for p in row] for row in self.A]
        self.log_B = [[math.log(p) for p in row] for row in self.B]

    def guess(self, step, observations):
        for fish_id, obs in enumerate(observations):
            self.fish_observations[fish_id].append(obs)

        # Start guessing after a certain number of time steps
        if step >= 90 and self.guesses_made < 70:
            fish_to_guess, species = self.select_fish_to_guess()
            self.guesses_made += 1
            return (fish_to_guess, species)
        return None

    def reveal(self, correct, fish_id, true_type):
        if correct:
            self.correct_guesses += 1
        self.known_types[fish_id] = true_type
        self.update_model(fish_id, true_type)

    def update_model(self, fish_id, true_type):
        obs_sequence = self.fish_observations[fish_id]

        # updaye the model
        self.A[true_type][true_type] += len(obs_sequence) - 1
        for obs in obs_sequence:
            self.B[true_type][obs] += 1

        # Normalization
        for i in range(self.n_species):
            sum_A = sum(self.A[i])
            sum_B = sum(self.B[i])
            self.A[i] = [a / sum_A for a in self.A[i]]
            self.B[i] = [b / sum_B for b in self.B[i]]

        self.log_A = [[math.log(p) for p in row] for row in self.A]
        self.log_B = [[math.log(p) for p in row] for row in self.B]

    def select_fish_to_guess(self):
        unknown_fish = [i for i, t in enumerate(self.known_types) if t == -1]
        if not unknown_fish:
            return random.randint(0, self.n_fish - 1), random.randint(0, self.n_species - 1)

        best_fish = max(unknown_fish, key=lambda i: len(self.fish_observations[i]))
        species = self.viterbi(best_fish)
        return best_fish, species

    def viterbi(self, fish_id):
        obs_sequence = self.fish_observations[fish_id]
        T = len(obs_sequence)

        # introduce
        delta = [[0 for _ in range(self.n_species)] for _ in range(2)]
        psi = [[0 for _ in range(self.n_species)] for _ in range(T)]

        # initialize
        for i in range(self.n_species):
            delta[0][i] = math.log(self.pi[i]) + self.log_B[i][obs_sequence[0]]

        # literation
        for t in range(1, T):
            for j in range(self.n_species):
                max_val = -float('inf')
                max_index = 0
                for i in range(self.n_species):
                    val = delta[(t-1)%2][i] + self.log_A[i][j]
                    if val > max_val:
                        max_val = val
                        max_index = i
                delta[t%2][j] = max_val + self.log_B[j][obs_sequence[t]]
                psi[t][j] = max_index
        return max(range(self.n_species), key=lambda i: delta[(T-1)%2][i])