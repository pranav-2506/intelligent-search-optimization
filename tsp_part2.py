import numpy as np
import time
import sys
import matplotlib.pyplot as plt
import os
import glob
import random
from statistics import median
import heapq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

# --- helper stuff ---
def get_matrix(fpath):
    # load the matrix from a file
    try:
        return np.loadtxt(fpath)
    except Exception as e:
        print(f"uh oh, cant load {fpath}")
        return None

def calc_cost(matrix, path):
    # Calculates the total cost of a path
    total_c = 0
    if not path: return float('inf')
    # loop thru the path and add up the costs
    for i in range(len(path)):
        total_c += matrix[path[i], path[(i + 1) % len(path)]]
    return total_c

# PART 1 ALGOS (for the comparison)

def nn_algo(matrix):
    n = matrix.shape[0]; path = [0]; visited = {0}; curr_city = 0
    while len(path) < n:
        next_guy = -1; min_dist = float('inf')
        for city in range(n):
            if city not in visited and matrix[curr_city, city] < min_dist:
                min_dist = matrix[curr_city, city]; next_guy = city
        if next_guy == -1: break
        path.append(next_guy); visited.add(next_guy); curr_city = next_guy
    return path, calc_cost(matrix, path)

def do_2opt(matrix, path):
    best_p, best_c = path[:], calc_cost(matrix, path)
    n, improved = len(path), True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                new_p = best_p[:i] + best_p[i:j+1][::-1] + best_p[j+1:]
                new_c = calc_cost(matrix, new_p)
                if new_c < best_c:
                    best_p, best_c, improved = new_p, new_c, True; break
            if improved: break
    return best_p, best_c

def nn_2opt_algo(matrix):
    initial_p, _ = nn_algo(matrix)
    return do_2opt(matrix, initial_p)

def rrnn_algo(matrix, k, num_repeats):
    n = matrix.shape[0]; best_p, best_c = [], float('inf')
    for _ in range(num_repeats):
        path, visited, curr_city = [0], {0}, 0
        while len(path) < n:
            neighbors = sorted([(matrix[curr_city, c], c) for c in range(n) if c not in visited])
            if not neighbors: break
            _, next_city = random.choice(neighbors[:k])
            path.append(next_city); visited.add(next_city); curr_city = next_city
        current_c = calc_cost(matrix, path)
        if current_c < best_c:
            best_c, best_p = current_c, path
    return best_p, best_c

# --- PART 2: A* STUFF ---

def h_mst(matrix, unvisited):
    # mst heuristic thingy
    if not unvisited:
        return 0
    
    unvisited_l = list(unvisited)
    sub_mat = matrix[np.ix_(unvisited_l, unvisited_l)]
    
    # scipy does the heavy lifting for mst
    csr_sub = csr_matrix(sub_mat)
    mst = minimum_spanning_tree(csr_sub)
    
    return mst.sum()

def a_star_funct(matrix):
    # this is the a* algo
    n = matrix.shape[0]
    start_node = 0
    nodes_checked = 0

    # queue stores (f_cost, g_cost, path_tuple, visited_set)
    # path has to be a tuple so i can use it as a dict key
    q = [(0, 0, (start_node,), {start_node})]
    g_costs = {((start_node,), frozenset({start_node})): 0}

    while q:
        _, g_cost, path, visited = heapq.heappop(q)
        nodes_checked += 1
        
        curr_city = path[-1]

        # check if we're done
        if len(visited) == n:
            final_c = g_cost + matrix[curr_city, start_node]
            final_p = list(path)
            return final_p, final_c, nodes_checked

        unvisited = set(range(n)) - visited
        h_cost = h_mst(matrix, unvisited | {curr_city})

        for neighbor in unvisited:
            new_g = g_cost + matrix[curr_city, neighbor]
            new_p = path + (neighbor,)
            new_v = visited | {neighbor}
            
            key = (new_p, frozenset(new_v))
            if key not in g_costs or new_g < g_costs[key]:
                g_costs[key] = new_g
                f_cost = new_g + h_cost
                heapq.heappush(q, (f_cost, new_g, new_p, new_v))

    return None, float('inf'), nodes_checked

# --- MAIN SCRIPT LOGIC ---

def run_one_file(fpath):
    # Runs A* on one file for the video
    print(f"--- runnin a* on {os.path.basename(fpath)} ---")
    matrix = get_matrix(fpath)
    if matrix is None: return

    s_time, s_cpu = time.time(), time.process_time()
    path, cost, nodes_checked = a_star_funct(matrix)
    e_time, e_cpu = time.time(), time.process_time()

    print(f"A* with MST Heuristic:")
    print(f"  Best Cost: {cost:.2f}")
    print(f"  Nodes Checked: {nodes_checked}")
    print(f"  Runtime: {(e_time - s_time):.4f} seconds")
    print(f"  CPU time: {(e_cpu - s_cpu):.4f} seconds")

def run_the_big_one(folder):
    # runs all the experiments and makes the plots
    print("--- Running Full Experiments for Part II ---")
    if not os.path.exists('plots'):
        os.makedirs('plots')

    f_pattern = os.path.join(folder, '*_random_adj_mat_*.txt')
    all_files = glob.glob(f_pattern)

    if not all_files:
        print(f"ERROR: couldnt find any files in {folder}, quitting")
        return

    sizes = sorted([int(os.path.basename(f).split('_')[0]) for f in all_files])
    matrices = {s: [get_matrix(f) for f in all_files if f.startswith(os.path.join(folder, str(s) + '_'))] for s in set(sizes)}
    
    # this is slow asl
    max_size = 10 
    sizes_to_run = sorted([s for s in set(sizes) if s <= max_size])
    print(f"found files for these sizes: {sorted(list(set(sizes)))}")
    print(f"runnin a* on sizes up to {max_size}: {sizes_to_run}\n")

    raw_data = {s: {'NN':[], 'NN2O':[], 'RRNN':[], 'A*':[]} for s in sizes_to_run}
    k, repeats = 1, 75

    for size in sizes_to_run:
        print(f"Processing size: {size}...")
        for mat in matrices[size]:
            raw_data[size]['NN'].append({'score': nn_algo(mat)[1], 'runtime': time.time(), 'cputime': time.process_time()})
            raw_data[size]['NN2O'].append({'score': nn_2opt_algo(mat)[1], 'runtime': time.time(), 'cputime': time.process_time()})
            raw_data[size]['RRNN'].append({'score': rrnn_algo(mat, k, repeats)[1], 'runtime': time.time(), 'cputime': time.process_time()})
            s_time, s_cpu = time.time(), time.process_time()
            _, cost, nodes = a_star_funct(mat)
            e_time, e_cpu = time.time(), time.process_time()
            raw_data[size]['A*'].append({'score': cost, 'runtime': e_time - s_time, 'cputime': e_cpu - s_cpu, 'nodes': nodes})

    med_data = {key: [] for key in ['NN_score_ratio', 'NN2O_score_ratio', 'RRNN_score_ratio', 'NN_rt_ratio', 'NN2O_rt_ratio', 'RRNN_rt_ratio', 'NN_ct_ratio', 'NN2O_ct_ratio', 'RRNN_ct_ratio', 'A*_nodes']}
    for size in sizes_to_run:
        astar_med_score = median([r['score'] for r in raw_data[size]['A*']])
        astar_med_rt = median([r['runtime'] for r in raw_data[size]['A*']])
        astar_med_ct = median([r['cputime'] for r in raw_data[size]['A*']])
        med_data['A*_nodes'].append(median([r['nodes'] for r in raw_data[size]['A*']]))
        for alg in ['NN', 'NN2O', 'RRNN']:
            alg_med_score = median([r['score'] for r in raw_data[size][alg]])
            alg_med_rt = median([r['runtime'] for r in raw_data[size][alg]])
            alg_med_ct = median([r['cputime'] for r in raw_data[size][alg]])
            med_data[f'{alg}_score_ratio'].append(alg_med_score / astar_med_score if astar_med_score else 0)
            med_data[f'{alg}_rt_ratio'].append(alg_med_rt / astar_med_rt if astar_med_rt else 0)
            med_data[f'{alg}_ct_ratio'].append(alg_med_ct / astar_med_ct if astar_med_ct else 0)

    print("\nGenerating plots...")
    plt.figure(figsize=(10, 6)); plt.plot(sizes_to_run, med_data['NN_score_ratio'], marker='o', label='NN'); plt.plot(sizes_to_run, med_data['NN2O_score_ratio'], marker='s', label='NN w/ 2-Opt'); plt.plot(sizes_to_run, med_data['RRNN_score_ratio'], marker='^', label='RRNN'); plt.axhline(y=1.0, color='r', linestyle='--', label='A* Optimal (Baseline)'); plt.title('Normalized Solution Cost (Compared to A*)'); plt.xlabel('Number of Cities'); plt.ylabel('Cost Ratio (Algo Cost / A* Cost)'); plt.legend(); plt.grid(True); plt.savefig('plots/part2_comparison_cost.png'); plt.close()

    for time_key, time_label in [('rt', 'Runtime'), ('ct', 'CPU Time')]:
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(sizes_to_run, med_data[f'NN_{time_key}_ratio'], marker='o', label=f'NN {time_label} Ratio')
        ax1.plot(sizes_to_run, med_data[f'NN2O_{time_key}_ratio'], marker='s', label=f'NN2O {time_label} Ratio')
        ax1.plot(sizes_to_run, med_data[f'RRNN_{time_key}_ratio'], marker='^', label=f'RRNN {time_label} Ratio')
        ax1.set_xlabel('Number of Cities'); ax1.set_ylabel(f'{time_label} Ratio (Algo Time / A* Time)'); ax1.set_yscale('log'); ax1.grid(True, which="both", ls="-")
        ax2 = ax1.twinx(); ax2.plot(sizes_to_run, med_data['A*_nodes'], color='purple', marker='x', linestyle=':', label='A* Nodes Expanded'); ax2.set_ylabel('Median Nodes Expanded by A*', color='purple'); ax2.tick_params(axis='y', labelcolor='purple'); ax2.set_yscale('log')
        fig.suptitle(f'Normalized {time_label} (Compared to A*) with Nodes Expanded'); fig.legend(loc="upper left", bbox_to_anchor=(0.1,0.9)); fig.tight_layout(rect=[0, 0, 1, 0.96]); plt.savefig(f'plots/part2_comparison_{time_key}.png'); plt.close()
    
    plt.figure(figsize=(10, 6)); plt.plot(sizes_to_run, med_data['A*_nodes'], marker='x'); plt.title('Growth of Nodes Expanded by A*'); plt.xlabel('Number of Cities'); plt.ylabel('Median Nodes Expanded'); plt.grid(True); plt.yscale('log'); plt.savefig('plots/part2_nodes_expanded.png'); plt.close()
    
    print("\n--- all done. plots are in the plots folder. ---")


if __name__ == "__main__":
    # lazy arg checking, will crash if we mess it up
    if sys.argv[1] == '--run-experiments':
        run_the_big_one(sys.argv[2])
    else:
        run_one_file(sys.argv[1])