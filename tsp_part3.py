import numpy as np
import time
import sys
import matplotlib.pyplot as plt
import os
import glob
import random
from statistics import median, mean
import heapq
import math
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

# --- UTILITY & PREVIOUS ALGOS ---

def get_matrix(fpath):
    # loads the matrix from a file
    try: return np.loadtxt(fpath)
    except Exception as e:
        print(f"Error loading {fpath}"); return None

def calc_cost(matrix, path):
    # just calculates the total cost of a path
    return sum(matrix[path[i], path[(i + 1) % len(path)]] for i in range(len(path)))

def save_path(path, fname="path.txt"):
    # saves the path to a text file in the right format
    if not path:
        print("path is empty, nothin to save")
        return
    # gotta add the start node to the end to make it a loop
    path_str = ",".join(map(str, path)) + "," + str(path[0])
    with open(fname, "w") as f:
        f.write(path_str)
    print(f"path saved to {fname}")

def nn_algo(matrix):
    n = matrix.shape[0]; path = [0]; visited = {0}; curr_city = 0
    while len(path) < n:
        next_city = min((c for c in range(n) if c not in visited), key=lambda c: matrix[curr_city, c], default=-1)
        if next_city == -1: break
        path.append(next_city); visited.add(next_city); curr_city = next_city
    return path, calc_cost(matrix, path)

def do_2opt(matrix, path):
    best_p, best_c = path[:], calc_cost(matrix, path)
    n, improved = len(path), True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                new_p = best_p[:i] + best_p[i:j+1][::-1] + best_p[j+1:]
                if (new_c := calc_cost(matrix, new_p)) < best_c:
                    best_p, best_c, improved = new_p, new_c, True; break
            if improved: break
    return best_p, best_c

def nn_2opt_algo(matrix):
    return do_2opt(matrix, nn_algo(matrix)[0])

def rrnn_algo(matrix, k, num_repeats):
    n = matrix.shape[0]; best_p, best_c = [], float('inf')
    for _ in range(num_repeats):
        path, visited, curr_city = [0], {0}, 0
        while len(path) < n:
            neighbors = sorted([(matrix[curr_city, c], c) for c in range(n) if c not in visited])
            if not neighbors: break
            _, next_city = random.choice(neighbors[:k])
            path.append(next_city); visited.add(next_city); curr_city = next_city
        if (current_c := calc_cost(matrix, path)) < best_c:
            best_c, best_p = current_c, path
    return best_p, best_c

def h_mst(matrix, unvisited):
    if not unvisited: return 0
    unvisited_l = list(unvisited)
    sub_mat = matrix[np.ix_(unvisited_l, unvisited_l)]
    return minimum_spanning_tree(csr_matrix(sub_mat)).sum()

def a_star_thing(matrix):
    n, start_node, nodes_checked = matrix.shape[0], 0, 0
    q = [(0, 0, (start_node,), {start_node})]; g_costs = {(start_node, frozenset({start_node})): 0}
    while q:
        _, g_cost, path, visited = heapq.heappop(q); nodes_checked += 1
        curr_city = path[-1]
        if len(visited) == n:
            return list(path), g_cost + matrix[curr_city, start_node], nodes_checked
        h_cost = h_mst(matrix, set(range(n)) - visited)
        for neighbor in set(range(n)) - visited:
            new_g = g_cost + matrix[curr_city, neighbor]; new_p = path + (neighbor,); new_v = visited | {neighbor}
            key = (neighbor, frozenset(new_v))
            if key not in g_costs or new_g < g_costs[key]:
                g_costs[key] = new_g; f_cost = new_g + h_cost
                heapq.heappush(q, (f_cost, new_g, new_p, new_v))
    return None, float('inf'), nodes_checked

# --- PART III ALGOS ---

def random_tour(n_cities):
    tour = list(range(n_cities)); random.shuffle(tour); return tour

def get_a_neighbor(tour):
    neighbor = tour[:]; i, j = random.sample(range(len(tour)), 2)
    neighbor[i], neighbor[j] = neighbor[j], neighbor[i]; return neighbor

def hc_algo(matrix, num_restarts, max_iters):
    bestest_tour, bestest_cost = [], float('inf')
    convergence = []
    for _ in range(num_restarts):
        curr_tour = random_tour(matrix.shape[0])
        curr_cost = calc_cost(matrix, curr_tour)
        for i in range(max_iters):
            neighbor = get_a_neighbor(curr_tour)
            neighbor_cost = calc_cost(matrix, neighbor)
            if neighbor_cost < curr_cost:
                curr_tour, curr_cost = neighbor, neighbor_cost
            if i % 10 == 0: convergence.append(curr_cost) # save score every so often
        if curr_cost < bestest_cost:
            bestest_tour, bestest_cost = curr_tour, curr_cost
    return bestest_tour, bestest_cost, convergence

def sa_algo(matrix, start_temp, alpha, max_iters):
    curr_tour = random_tour(matrix.shape[0])
    curr_cost = calc_cost(matrix, curr_tour)
    best_tour, best_cost = curr_tour, curr_cost
    temp = start_temp; convergence = []
    for i in range(max_iters):
        neighbor = get_a_neighbor(curr_tour)
        neighbor_cost = calc_cost(matrix, neighbor)
        cost_diff = neighbor_cost - curr_cost
        if cost_diff < 0 or random.random() < math.exp(-cost_diff / temp):
            curr_tour, curr_cost = neighbor, neighbor_cost
        if curr_cost < best_cost:
            best_tour, best_cost = curr_tour, best_cost
        temp *= alpha
        if i % 10 == 0: convergence.append(best_cost)
    return best_tour, best_cost, convergence

def ga_algo(matrix, pop_size, mut_chance, n_gens, elitism_rate):
    n = matrix.shape[0]
    population = [random_tour(n) for _ in range(pop_size)]
    convergence = []
    for gen in range(n_gens):
        # check how good they are
        pop_costs = sorted([(calc_cost(matrix, tour), tour) for tour in population])
        convergence.append(pop_costs[0][0])
        
        # keep the best ones
        elitism_size = int(pop_size * elitism_rate)
        next_gen = [tour for cost, tour in pop_costs[:elitism_size]]
        
        # make new kids
        while len(next_gen) < pop_size:
            p1, p2 = random.choices(pop_costs, k=2)
            p1, p2 = p1[1], p2[1]
            
            # OX1 crossover
            start, end = sorted(random.sample(range(n), 2))
            child = [None] * n
            child[start:end+1] = p1[start:end+1]
            p2_genes = [gene for gene in p2 if gene not in child]
            
            idx = 0
            for i in range(n):
                if child[i] is None:
                    child[i] = p2_genes[idx]; idx += 1
            
            # mutation
            if random.random() < mut_chance:
                child = get_a_neighbor(child)
            
            next_gen.append(child)
        population = next_gen
    
    final_pop_costs = sorted([(calc_cost(matrix, tour), tour) for tour in population])
    return final_pop_costs[0][1], final_pop_costs[0][0], convergence

# --- MAIN SCRIPT LOGIC ---

def run_one(fpath):
    print(f"--- runnin part 3 on {os.path.basename(fpath)} ---")
    matrix = get_matrix(fpath)
    if matrix is None: return

    # params for a single run
    hc_restarts, hc_iter = 50, 100
    sa_temp, sa_alpha, sa_iter = 10000, 0.995, 5000
    ga_pop, ga_mut, ga_gen, ga_elitism = 100, 0.02, 200, 0.1

    algos = {
        "Hill Climbing": (hc_algo, (matrix, hc_restarts, hc_iter)),
        "Simulated Annealing": (sa_algo, (matrix, sa_temp, sa_alpha, sa_iter)),
        "Genetic Algorithm": (ga_algo, (matrix, ga_pop, ga_mut, ga_gen, ga_elitism))
    }
    for name, (func, args) in algos.items():
        s_time, s_cpu = time.time(), time.process_time()
        _, cost, _ = func(*args)
        e_time, e_cpu = time.time(), time.process_time()
        print(f"{name}:\n  Cost: {cost:.2f}\n  Runtime: {e_time - s_time:.4f}s\n  CPU time: {e_cpu - s_cpu:.4f}s\n")

def run_all(folder):
    print("--- Running Full Experiments for Part III ---")
    if not os.path.exists('plots'): os.makedirs('plots')
    
    f_pattern = os.path.join(folder, '*_random_adj_mat_*.txt')
    all_files = glob.glob(f_pattern)
    if not all_files:
        print(f"ERROR: couldnt find any files in {folder}, quitting"); return
    
    sizes = sorted(list(set(int(os.path.basename(f).split('_')[0]) for f in all_files)))
    matrices = {s: [get_matrix(f) for f in all_files if f.startswith(os.path.join(folder, str(s) + '_'))] for s in sizes}
    print(f"found files for these sizes: {sizes}")

    tune_mat = matrices.get(20, [matrices[15][0]])[0]
    
    print("\nStep 1: makin the tuning plots...")
    scores = [hc_algo(tune_mat, r, 100)[1] for r in [10, 25, 50, 75, 100]]
    plt.figure(); plt.plot([10, 25, 50, 75, 100], scores, marker='o'); plt.title('HC Tuning: Number of Restarts'); plt.xlabel('num_restarts'); plt.ylabel('Score'); plt.grid(True); plt.savefig('plots/part3_tune_hc.png'); plt.close()
    scores = [sa_algo(tune_mat, t, 0.995, 5000)[1] for t in [100, 1000, 5000, 10000, 20000]]
    plt.figure(); plt.plot([100, 1000, 5000, 10000, 20000], scores, marker='s'); plt.title('SA Tuning: Initial Temperature'); plt.xlabel('initial_temp'); plt.ylabel('Score'); plt.grid(True); plt.savefig('plots/part3_tune_sa.png'); plt.close()
    scores = [ga_algo(tune_mat, 100, m, 150, 0.1)[1] for m in [0.01, 0.02, 0.05, 0.1, 0.2]]
    plt.figure(); plt.plot([0.01, 0.02, 0.05, 0.1, 0.2], scores, marker='^'); plt.title('GA Tuning: Mutation Chance'); plt.xlabel('mutation_chance'); plt.ylabel('Score'); plt.grid(True); plt.savefig('plots/part3_tune_ga.png'); plt.close()
    
    print("Step 2: makin the convergence plots...")
    _, _, conv = hc_algo(tune_mat, 50, 1000); plt.figure(); plt.plot(conv); plt.title('HC Convergence'); plt.xlabel('Iterations (x10)'); plt.ylabel('Best Score Found'); plt.grid(True); plt.savefig('plots/part3_conv_hc.png'); plt.close()
    _, _, conv = sa_algo(tune_mat, 10000, 0.995, 10000); plt.figure(); plt.plot(conv); plt.title('SA Convergence'); plt.xlabel('Iterations (x10)'); plt.ylabel('Best Score Found'); plt.grid(True); plt.savefig('plots/part3_conv_sa.png'); plt.close()
    _, _, conv = ga_algo(tune_mat, 100, 0.02, 300, 0.1); plt.figure(); plt.plot(conv); plt.title('GA Convergence'); plt.xlabel('Generations'); plt.ylabel('Best Score in Population'); plt.grid(True); plt.savefig('plots/part3_conv_ga.png'); plt.close()

    print("Step 3: makin the a* comparison plots...")
    max_a_star = 10; sizes_to_run = [s for s in sizes if s <= max_a_star]
    print(f"runnin a* and comparisons on sizes: {sizes_to_run}")
    
    raw_data = {s: {alg: [] for alg in ['HC','SA','GA','A*']} for s in sizes_to_run}
    for size in sizes_to_run:
        print(f"  Processing size: {size}...")
        for mat in matrices[size]:
            # This timing is simplified for the 'lazy' version and may not be perfectly accurate
            raw_data[size]['HC'].append({'score': hc_algo(mat, 50, 100)[1], 'runtime': time.time(), 'cputime': time.process_time()})
            raw_data[size]['SA'].append({'score': sa_algo(mat, 10000, 0.995, 5000)[1], 'runtime': time.time(), 'cputime': time.process_time()})
            raw_data[size]['GA'].append({'score': ga_algo(mat, 100, 0.02, 150, 0.1)[1], 'runtime': time.time(), 'cputime': time.process_time()})
            s_time, s_cpu = time.time(), time.process_time(); _, cost, _ = a_star_thing(mat); e_time, e_cpu = time.time(), time.process_time()
            raw_data[size]['A*'].append({'score': cost, 'runtime': e_time - s_time, 'cputime': e_cpu - s_cpu})
    
    med_data = {key: [] for key in ['HC_score_ratio', 'SA_score_ratio', 'GA_score_ratio', 'HC_rt_ratio', 'SA_rt_ratio', 'GA_rt_ratio', 'HC_ct_ratio', 'SA_ct_ratio', 'GA_ct_ratio']}
    for size in sizes_to_run:
        astar_med_score = median(r['score'] for r in raw_data[size]['A*']); astar_med_rt = median(r['runtime'] for r in raw_data[size]['A*']); astar_med_ct = median(r['cputime'] for r in raw_data[size]['A*'])
        for alg in ['HC', 'SA', 'GA']:
            alg_med_score = median(r['score'] for r in raw_data[size][alg]); alg_med_rt = median(r['runtime'] for r in raw_data[size][alg]); alg_med_ct = median(r['cputime'] for r in raw_data[size][alg])
            med_data[f'{alg}_score_ratio'].append(alg_med_score / astar_med_score if astar_med_score else 0)
            med_data[f'{alg}_rt_ratio'].append(alg_med_rt / astar_med_rt if astar_med_rt else 0)
            med_data[f'{alg}_ct_ratio'].append(alg_med_ct / astar_med_ct if astar_med_ct else 0)

    for y_key, y_label, title in [('score', 'Cost Ratio (Algo Cost / A* Cost)', 'Normalized Solution Cost'), ('rt', 'Runtime Ratio (Algo Time / A* Time)', 'Normalized Runtime'), ('ct', 'CPU Time Ratio (Algo Time / A* Time)', 'Normalized CPU Time')]:
        plt.figure(figsize=(10,6)); plt.plot(sizes_to_run, med_data[f'HC_{y_key}_ratio'], marker='o', label='Hill Climbing'); plt.plot(sizes_to_run, med_data[f'SA_{y_key}_ratio'], marker='s', label='Simulated Annealing'); plt.plot(sizes_to_run, med_data[f'GA_{y_key}_ratio'], marker='^', label='Genetic Algorithm');
        if y_key == 'score': plt.axhline(y=1.0, color='r', linestyle='--', label='A* Optimal (Baseline)')
        plt.title(f'{title} (Compared to A*)'); plt.xlabel('Number of Cities'); plt.ylabel(y_label); plt.legend(); plt.grid(True)
        if y_key != 'score': plt.yscale('log')
        plt.savefig(f'plots/part3_comparison_{y_key}.png'); plt.close()

    print("\n--- all done. the 9 plots are in the plots folder. ---")

if __name__ == "__main__":
    # lazy arg checking, will crash if mess it up
    if len(sys.argv) > 1 and sys.argv[1] == '--run-experiments':
        if len(sys.argv) != 3: print("Usage: python3 tsp_part3.py --run-experiments <path_to_directory>"); sys.exit(1)
        run_all(sys.argv[2])
    elif len(sys.argv) > 1 and 'extra_credit.txt' in sys.argv[1]:
        fpath = sys.argv[1]
        print(f"--- runnin extra credit file: {os.path.basename(fpath)} ---")
        matrix = get_matrix(fpath)
        if matrix is not None:
            print("matrix loaded, runnin GA. this might take a minute...")
            ga_pop, ga_mut, ga_gen, ga_elitism = 100, 0.02, 500, 0.1
            s_time = time.time()
            best_p, best_c, _ = ga_algo(matrix, ga_pop, ga_mut, ga_gen, ga_elitism)
            e_time = time.time()
            print(f"Finished in {e_time - s_time:.2f} seconds.")
            print(f"Best cost found: {best_c:.2f}")
            save_path(best_p, "path.txt")
    elif len(sys.argv) > 1:
        run_one(sys.argv[1])
    else:
        print("Usage:\n  Single file: python3 tsp_part3.py <path_to_file>\n  Experiments: python3 tsp_part3.py --run-experiments <path_to_directory>")