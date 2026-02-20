import numpy as np
import time
import sys
import matplotlib.pyplot as plt
import os
import glob
import random
from statistics import median

# helper stuff

def get_matrix(fpath):
    """loads the matrix from a file"""
    try:
        return np.loadtxt(fpath)
    except:
        print(f"uh oh, cant load {fpath}")
        return None

def calc_cost(matrix, path):
    """Calculates the total cost of a path"""
    total_c = 0
    if not path: return float('inf')
    for i in range(len(path)):
        total_c += matrix[path[i], path[(i + 1) % len(path)]]
    return total_c

# the algs

def nn_algo(matrix):
    n = matrix.shape[0]
    start = 0
    path = [start]
    visited = {start}

    curr_city = start
    while len(path) < n:
        next_guy = -1
        min_dist = float('inf')
        for city in range(n):
            if city not in visited:
                dist = matrix[curr_city, city]
                if dist < min_dist:
                    min_dist = dist
                    next_guy = city
        
        if next_guy == -1: break # shouldnt happen
        path.append(next_guy)
        visited.add(next_guy)
        curr_city = next_guy
        
    cost = calc_cost(matrix, path)
    return path, cost

def do_2opt(matrix, path):
    """this tries to fix the path by swapping"""
    best_p = path[:]
    best_c = calc_cost(matrix, best_p)
    n = len(path)
    improved = True

    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                new_p = best_p[:i] + best_p[i:j+1][::-1] + best_p[j+1:]
                new_c = calc_cost(matrix, new_p)
                
                if new_c < best_c:
                    best_p = new_p
                    best_c = new_c
                    improved = True
                    # project instruction said to restart when a swap is found so i brake below
                    break 
            if improved:
                break
    return best_p, best_c


def nn_2opt_algo(matrix):
    """first nn then 2-opt"""
    initial_p, _ = nn_algo(matrix)
    opt_p, opt_c = do_2opt(matrix, initial_p)
    return opt_p, opt_c

def rrnn_algo(matrix, k, num_repeats):
    """this one is like nn but with some randomness"""
    n = matrix.shape[0]
    bestest_path = []
    bestest_cost = float('inf')

    for _ in range(num_repeats):
        start = 0
        path = [start]
        visited = {start}
        curr_city = start

        while len(path) < n:
            neighbors = []
            for city in range(n):
                if city not in visited:
                    neighbors.append((matrix[curr_city, city], city))
            neighbors.sort()
            k_closest = neighbors[:k]
            
            if not k_closest:
                break 
            
            # pick one of the k-closest randomly
            _, next_city = random.choice(k_closest)
            
            path.append(next_city)
            visited.add(next_city)
            curr_city = next_city

        current_c = calc_cost(matrix, path)
        if current_c < bestest_cost:
            bestest_cost = current_c
            bestest_path = path
            
    return bestest_path, bestest_cost

# for runnin experiments and makin plots

def run_one_file(fpath):
    """Runs all the algos on one file and prints stuff"""
    print(f"--- running on {os.path.basename(fpath)} ---")
    matrix = get_matrix(fpath)
    if matrix is None: return

    # NN
    s_time = time.time(); s_cpu = time.process_time()
    _, nn_c = nn_algo(matrix)
    e_time = time.time(); e_cpu = time.process_time()
    print(f"Nearest Neighbor (NN):")
    print(f"  Cost: {nn_c:.2f}")
    print(f"  Runtime: {(e_time - s_time) * 1000:.4f} ms")
    print(f"  CPU time: {(e_cpu - s_cpu) * 1000:.4f} ms\n")

    # NN with 2-Opt
    s_time = time.time(); s_cpu = time.process_time()
    _, nn2opt_c = nn_2opt_algo(matrix)
    e_time = time.time(); e_cpu = time.process_time()
    print(f"NN w/ 2-Opt (NN2O):")
    print(f"  Cost: {nn2opt_c:.2f}")
    print(f"  Runtime: {(e_time - s_time) * 1000:.4f} ms")
    print(f"  CPU time: {(e_cpu - s_cpu) * 1000:.4f} ms\n")
    
    # RRNN
    k, repeats = 3, 50 
    s_time = time.time(); s_cpu = time.process_time()
    _, rrnn_c = rrnn_algo(matrix, k, repeats)
    e_time = time.time(); e_cpu = time.process_time()
    print(f"Repeated Random NN (RRNN) (k={k}, repeats={repeats}):")
    print(f"  Cost: {rrnn_c:.2f}")
    print(f"  Runtime: {(e_time - s_time) * 1000:.4f} ms")
    print(f"  CPU time: {(e_cpu - s_cpu) * 1000:.4f} ms\n")

def run_the_big_one(folder):
    """this is the main function that does all the work"""
    print("--- Running The Full Experiment ---")
    if not os.path.exists('plots'):
        os.makedirs('plots')
    
    f_pattern = os.path.join(folder, '*_random_adj_mat_*.txt')
    all_files = glob.glob(f_pattern)

    if not all_files:
        print(f"coundnt find any files in {folder}, exiting")
        return

    sizes = sorted(list(set([int(os.path.basename(f).split('_')[0]) for f in all_files])))
    matrices = {s: [get_matrix(f) for f in all_files if f.startswith(os.path.join(folder, str(s) + '_'))] for s in sizes}

    print(f"Found matrices for city sizes: {sizes}")
    
    #  findin best params for rrnn 
    print("\nStep 1: finding best rrnn params...")
    ks = [1, 2, 3, 4, 5]
    repeats = [10, 25, 50, 75, 100]
    
    tune_size = 15 if 15 in sizes else sizes[len(sizes)//2]
    tune_mats = matrices.get(tune_size)
    print(f"Tuning with matrices of size {tune_size}...")

    k_scores = []
    fixed_r = 50
    for k in ks:
        scores = [rrnn_algo(mat, k, fixed_r)[1] for mat in tune_mats]
        k_scores.append(median(scores))
        
    r_scores = []
    fixed_k_val = 3
    for r in repeats:
        scores = [rrnn_algo(mat, fixed_k_val, r)[1] for mat in tune_mats]
        r_scores.append(median(scores))

    best_k_val = ks[np.argmin(k_scores)]
    best_r_val = repeats[np.argmin(r_scores)]
    print(f"best params i found: k={best_k_val}, num_repeats={best_r_val}")
    
    plt.figure(); plt.plot(ks, k_scores, marker='o'); plt.title('RRNN Tuning: k (repeats=50)'); plt.xlabel('k'); plt.ylabel('Median Score'); plt.grid(True); plt.savefig('plots/part1_rrnn_tuning_k.png'); plt.close()
    plt.figure(); plt.plot(repeats, r_scores, marker='s'); plt.title(f'RRNN Tuning: num_repeats (k={fixed_k_val})'); plt.xlabel('Number of Repeats'); plt.ylabel('Median Score'); plt.grid(True); plt.savefig('plots/part1_rrnn_tuning_repeats.png'); plt.close()
    
    # compare the algos
    print("\nStep 2: Comparing the algos...")
    results = {'NN': {}, 'NN2O': {}, 'RRNN': {}}
    for alg in results: results[alg] = {'scores': [], 'runtimes': [], 'cputimes': []}

    sizes_to_run = [s for s in sizes if 5 <= s <= 30]
    print(f"Running comparison on sizes: {sizes_to_run}")

    for s in sizes_to_run:
        print(f"  Processing size: {s}")
        
        nn_d, nn2o_d, rrnn_d = ({'s':[],'rt':[],'ct':[]} for _ in range(3))
        
        for mat in matrices[s]:
            # this part is kinda slow
            s_time, s_cpu = time.time(), time.process_time(); _, cost = nn_algo(mat); e_time, e_cpu = time.time(), time.process_time(); nn_d['s'].append(cost); nn_d['rt'].append(e_time - s_time); nn_d['ct'].append(e_cpu - s_cpu)
            s_time, s_cpu = time.time(), time.process_time(); _, cost = nn_2opt_algo(mat); e_time, e_cpu = time.time(), time.process_time(); nn2o_d['s'].append(cost); nn2o_d['rt'].append(e_time - s_time); nn2o_d['ct'].append(e_cpu - s_cpu)
            s_time, s_cpu = time.time(), time.process_time(); _, cost = rrnn_algo(mat, best_k_val, best_r_val); e_time, e_cpu = time.time(), time.process_time(); rrnn_d['s'].append(cost); rrnn_d['rt'].append(e_time - s_time); rrnn_d['ct'].append(e_cpu - s_cpu)
            
        for alg, data in [('NN', nn_d), ('NN2O', nn2o_d), ('RRNN', rrnn_d)]:
            results[alg]['scores'].append(median(data['s'])); results[alg]['runtimes'].append(median(data['rt'])); results[alg]['cputimes'].append(median(data['ct']))

    #  makin the plots
    for y_key, y_label, title, is_log in [('scores', 'Median Tour Cost', 'Solution Cost', False), ('runtimes', 'Median Runtime (seconds)', 'Runtime', True), ('cputimes', 'Median CPU Time (seconds)', 'CPU Time', True)]:
        plt.figure(figsize=(10, 6))
        plt.plot(sizes_to_run, results['NN'][y_key], marker='o', label='NN')
        plt.plot(sizes_to_run, results['NN2O'][y_key], marker='s', label='NN w/ 2-Opt')
        plt.plot(sizes_to_run, results['RRNN'][y_key], marker='^', label=f'RRNN (k={best_k_val}, r={best_r_val})')
        plt.title(f'Algo Performance: {title}'); plt.xlabel('Number of Cities'); plt.ylabel(y_label); plt.legend(); plt.grid(True)
        if is_log: plt.yscale('log')
        plt.savefig(f'plots/part1_comparison_{y_key}.png'); plt.close()

    print("\n--- all done. plots are in the plots folder. ---")


if __name__ == "__main__":
    if sys.argv[1] == '--run-experiments':
        run_the_big_one(sys.argv[2])
    else:
        run_one_file(sys.argv[1])
