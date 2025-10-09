import os
from tqdm import tqdm
import sys
# sys.path.append(os.path.join('..','..','..'))


# Get the project root directory
# project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
# sys.path.append(project_root)

# Get the current file directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Project root directory
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))

# Add the project root to sys.path
if project_root not in sys.path:
    sys.path.append(project_root)

print("sys.path:", sys.path)  # Verify that the project root was added correctly



import sys
print("sys.path:", sys.path)

from src.utils import print_to_txt
from src.config import RESULT_DIR

from linear_src.linear_env import LinearEnv
from linear_src.linear_algorithm import LP
from linear_src.utils import Get_edge_to_path

from linear_helper import parse_args


from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import os
def benchmark(props):
    env = LinearEnv(props)
    candidate_path = env.pij
    edge_to_path = Get_edge_to_path(env.G, candidate_path)
    
    
    import random

    # Fix seed to ensure the same edges are selected each run
    random.seed(42)

    # Find edges that have paths
    has_path_edges = [edge for edge, paths in edge_to_path.items() if paths]
    has_path_edges =[(132,28),(62,154),(154, 76)]

    # Check if there are enough edges with paths
    if has_path_edges:
        # If available edges are fewer than failure_num, can only remove all related paths
        n = min(int(props.failure_num), len(has_path_edges))
        
        # Randomly select n edges with paths
        random_edges = random.sample(has_path_edges, n)
        print(f"Randomly selected {n} edges with paths: {random_edges}")

    # Mark paths to be deleted (deduplicated)
    paths_to_remove = set()

    for edge in random_edges:
        if edge in edge_to_path:
            # Get all paths passing through edge
            paths = edge_to_path[edge]
            
            for path in paths:
                start, end, index = path[0], path[1], path[2]
                if (start, end) in candidate_path:
                    # Use a set to ensure uniqueness
                    paths_to_remove.add((start, end, index))

    # Group paths_to_remove by (start, end) and sort indices in descending order
    from collections import defaultdict
    grouped_paths = defaultdict(list)
    for start, end, index in paths_to_remove:
        grouped_paths[(start, end)].append(index)
    
    # Remove paths in batches
    for (start, end), indices in grouped_paths.items():
        # Sort indices in descending order
        indices.sort(reverse=True)
        for index in indices:
            if (start, end) in candidate_path:
                try:
                    del candidate_path[(start, end)][index]
                    print(f"Removed path index {index} on edge ({start}, {end})")
                except ValueError:
                    print(f"Path index {index} not found for edge ({start}, {end}) in candidate_path")
    edge_to_path = Get_edge_to_path(env.G, candidate_path)
    

    if props.TE_solver == 'LP':
        algorithm = LP(props, env.G, candidate_path, edge_to_path)
    if props.mode == 'test':
        dm_list = env.simulator.test_hist.tms
        opt_path = os.path.join(project_root, "Data", props.topo_name, "test", '20.opt')  
        if props.failure_num =='0':  
            time_save_path = os.path.join(RESULT_DIR, props.topo_name, props.TE_solver, 'time.txt')
        else:
            opt_list = env.simulator.test_hist.opts
            result_save_path = os.path.join(RESULT_DIR,props.failure_num, props.topo_name, props.TE_solver, 'result.txt')
            time_save_path = os.path.join(RESULT_DIR,props.failure_num, props.topo_name, props.TE_solver, 'time.txt')  
        
    else:
        dm_list = env.simulator.train_hist.tms
        opt_path = os.path.join(project_root, "Data", props.topo_name, "train", '20.opt')
        
        
        
    
    result_list = []
    lp_times = []
    # result_save_path = os.path.join(RESULT_DIR, props.topo_name, props.TE_solver, 'result.txt')
    opts = []
    for index in tqdm(range(len(dm_list))):
        demands = dm_list[index]
        demands = demands
        mlu0, path_routing_weight,lp_time = algorithm.lp(demands)
        lp_times.append(lp_time)
        if props.failure_num =='0':
            opts.append(mlu0)
        else:
            result_list.append(mlu0 / opt_list[index])

    def ensure_dir_exists(file_path):
        directory = os.path.dirname(file_path)
        if not os.path.exists(directory):
            os.makedirs(directory)


    if props.mode == 'test':   
        if props.failure_num =='0':
            ensure_dir_exists(time_save_path)
            print_to_txt(lp_times, time_save_path)
            with open(opt_path, 'w') as f:
                for result in opts:
                    f.write(f"{result}" + '\n')
        else:
            ensure_dir_exists(result_save_path)
            print_to_txt(result_list, result_save_path)
    else:
        with open(opt_path, 'w') as f:
            for result in opts:
                f.write(f"{result}" + '\n')


if __name__ == '__main__':
    props = parse_args(sys.argv[1:])
    benchmark(props)
