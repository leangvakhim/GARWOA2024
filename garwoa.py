import numpy as np
import math
from tqdm import tqdm

class garwoa:
    def __init__(self, obj_func, dim, lb, ub, pop_size, max_iter_ga, max_iter_rwoa):
        self.obj_func = obj_func
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.pop_size = pop_size
        self.max_iter_ga = max_iter_ga
        self.max_iter_rwoa = max_iter_rwoa

        self.best_score = float('inf')
        self.best_pos = np.zeros(dim)

        # GA parameters
        self.mutation_rate = 0.1
        self.crossover_rate = 0.8

        # RWOA parameters
        self.beta = 1.5

    def calculate_fitness(self, population):
        fitness = np.zeros(self.pop_size)
        for i in range(self.pop_size):
            score = self.obj_func(population[i])
            fitness[i] = score

            if score < self.best_score:
                self.best_score = score
                self.best_pos = population[i, :].copy()

        return fitness

    def selection_roulette(self, fitness, population):
        # eq 10
        inv_fitness = 1.0 / (fitness + 1e-10)
        prob = inv_fitness / np.sum(inv_fitness)

        cum_prob = np.cumsum(prob)

        selected_indices = []
        for _ in range(self.pop_size):
            r = np.random.rand()
            for i, p in enumerate(cum_prob):
                if r <= p:
                    selected_indices.append(i)
                    break
        return population[selected_indices]

    def crossover(self, parent1, parent2):
        # eq 11
        if np.random.rand() < self.crossover_rate:
            b = np.random.rand()
            child1 = parent1 * (1 - b) + parent2 * b
            child2 = parent2 * (1 - b) + parent1 * b
            return child1, child2

        return parent1, parent2

    def mutation(self, individual, current_iter):
        if np.random.rand() < self.mutation_rate:
            # eq 13
            r2 = np.random.rand()
            fg = r2 * (1 - current_iter / self.max_iter_ga) ** 2

            j = np.random.randint(0, self.dim)
            r = np.random.rand()

            # eq 12
            if r >= 0.5:
                individual[j] = individual[j] + (self.ub - individual[j]) * fg
            else:
                individual[j] = individual[j] + (self.lb - individual[j]) * fg

        return np.clip(individual, self.lb, self.ub)

    def spm_chaotic_map(self):
        # eq 19
        eta = 0.4
        mu = 0.6
        x = np.random.rand()
        sequence = []

        for _ in range(self.pop_size * self.dim):
            if 0 <= x < eta:
                x = (x / eta + mu * np.sin(np.pi * x) + np.random.rand()) % 1
            elif eta <= x < 0.5:
                x = ((x / eta) / (0.5 - eta) + mu * np.sin(np.pi * x) + np.random.rand()) % 1
            elif 0.5 <= x < 1 - eta:
                x = ((1 - x / eta) / (0.5 - eta) + mu * np.sin(np.pi * (1 - x)) + np.random.rand()) % 1
            else:
                x = ((1 - x) / eta + mu * np.sin(np.pi * (1 - x)) + np.random.rand()) % 1
            sequence.append(x)

        return np.array(sequence).reshape(self.pop_size, self.dim)

    def levy_flight(self):
        # eq 23
        sigma_num = math.gamma(1 + self.beta) * math.sin(math.pi * self.beta / 2)
        sigma_den = math.gamma((1 + self.beta) / 2) * self.beta * 2 ** ((self.beta - 1) / 2)
        sigma = (sigma_num / sigma_den) ** (1 / self.beta)

        u = np.random.normal(0, sigma, size=self.dim)
        v = np.random.normal(0, 1, size=self.dim)
        # eq 22
        step = u / (np.abs(v) ** (1 / self.beta))
        return step

    def run(self):
        population = np.random.uniform(self.lb, self.ub, (self.pop_size, self.dim))
        fitness = self.calculate_fitness(population)

        for t in tqdm(range(self.max_iter_ga), desc="GARWOA Progress: "):
            selected_pop = self.selection_roulette(fitness, population)
            new_pop = []

            for i in range(0, self.pop_size, 2):
                p1 = selected_pop[i]
                p2 = selected_pop[(i + 1) % self.pop_size]
                c1, c2 = self.crossover(p1, p2)
                new_pop.extend([c1, c2])

            new_pop = np.array(new_pop)[:self.pop_size]

            for i in range(self.pop_size):
                new_pop[i] = self.mutation(new_pop[i], t)

            population = new_pop
            fitness = self.calculate_fitness(population)

        # print(f"GA best score: {self.best_score:.4e}")

        spm_vals = self.spm_chaotic_map()
        population = self.lb + spm_vals * (self.ub - self.lb)
        population[0] = self.best_pos
        fitness = self.calculate_fitness(population)

        for t in range(self.max_iter_rwoa):
            a = 1 + np.cos(np.pi * t / self.max_iter_rwoa)
            a2 = -1 + t * ((-1)/self.max_iter_rwoa)
            for i in range(self.pop_size):
                r1 = np.random.rand()
                r2 = np.random.rand()

                A = 2 * a * r1 - a
                C = 2 * r2

                b = 1
                l = np.random.uniform(-1, 1)
                p = np.random.rand()

                if p < 0.5:
                    if np.abs(A) < 1:
                        # eq 15
                        d = abs(C * self.best_pos - population[i])
                        population[i] = self.best_pos - A * d
                    else:
                        # eq 15
                        rand_idx = np.random.randint(0, self.pop_size)
                        rand_whale = population[rand_idx]
                        d = abs(C * rand_whale - population[i])
                        population[i] = rand_whale - A * d
                else:
                    # eq 14
                    d_prime = abs(self.best_pos - population[i])
                    population[i] = d_prime * np.exp(b * l) * np.cos(2 * np.pi * l) + self.best_pos

            # eq 21
            for i in range(self.pop_size):
                if np.random.rand() < 0.5:
                    levy = self.levy_flight()
                    alpha = 0.01
                    population[i] = population[i] + alpha * levy * population[i]

            population = np.clip(population, self.lb, self.ub)
            fitness = self.calculate_fitness(population)

        return self.best_score, self.best_pos



