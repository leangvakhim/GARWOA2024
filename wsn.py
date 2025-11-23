import numpy as np
import matplotlib.pyplot as plt
from garwoa import garwoa

class wsn:
    def __init__(self, w, h, num_nodes, sensing_radius):
        self.w = w
        self.h = h
        self.num_nodes = num_nodes
        self.sensing_radius = sensing_radius

        self.grid_resolution = 1.0
        self.grid_points = []
        for x in np.arange(0, w, self.grid_resolution):
            for y in np.arange(0, h, self.grid_resolution):
                self.grid_points.append([x, y])
        self.grid_points = np.array(self.grid_points)
        self.num_grid_points = len(self.grid_points)

    def objective_function(self, position_vector):
        nodes = position_vector.reshape((self.num_nodes, 2))
        covered_points = 0
        for point in self.grid_points:
            dists = np.sqrt(np.sum((nodes - point) ** 2, axis=1))
            if np.min(dists) <= self.sensing_radius:
                covered_points += 1
        coverage_ratio = covered_points / self.num_grid_points
        return -coverage_ratio

    def run_simulation(self):
        dim = self.num_nodes * 2
        lb = 0
        ub = self.w
        optimizer = garwoa(self.objective_function, dim, lb, ub, pop_size=100, max_iter_ga=100, max_iter_rwoa=100)
        best_score, best_pos = optimizer.run()
        final_coverage = -best_score
        print(f"Final coverage: {final_coverage * 100:.2f}%")
        self.plot_solution(best_pos, final_coverage)

    def plot_solution(self, best_pos, coverage):
        nodes = best_pos.reshape((self.num_nodes, 2))
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(0, self.w)
        ax.set_ylim(0, self.h)
        ax.set_aspect('equal')
        ax.set_title(f'GARWOA Coverage: {coverage * 100:.2f}%')
        for node in nodes:
            circle = plt.Circle((node[0], node[1]), self.sensing_radius, color='r', alpha=0.2)
            ax.add_artist(circle)
            ax.plot(node[0], node[1], 'b.', markersize=1)
        plt.grid(True)
        plt.xlabel('Width (m)')
        plt.ylabel('Height (m)')
        plt.show()

if __name__ == "__main__":
    wsn_test = wsn(w=50, h=50, num_nodes=40, sensing_radius=5)
    wsn_test.run_simulation()