import os
from tqdm import tqdm
import sys
import random
# 获取当前文件的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 项目根目录
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
# 添加项目根目录到 sys.path
if project_root not in sys.path:
    sys.path.append(project_root)
from src.utils import print_to_txt
from src.config import RESULT_DIR
from linear_src.linear_env import LinearEnv
from linear_src.linear_algorithm import SSDO
from linear_src.utils import Get_edge_to_path
from linear_helper import parse_args
import pandas as pd
from tqdm import tqdm
import os

def benchmark(props):
    env = LinearEnv(props)
    candidate_path = env.pij
    edge_to_path = Get_edge_to_path(env.G, candidate_path)
    import random
    # 固定种子，确保每次运行时选择的边是相同的
    random.seed(42)
    # 找到有路径的边
    has_path_edges = [edge for edge, paths in edge_to_path.items() if paths]
    has_path_edges =[(132,28),(80,132),(154, 76)]
    # 检查是否有足够的有路径的边
    if has_path_edges:
        # 如果可用边少于 failure_num，只能移除所有相关路径
        n = min(int(props.failure_num), len(has_path_edges))        
        # 随机选择 n 条有路径的边
        random_edges = random.sample(has_path_edges, n)
        print(f"随机选择的 {n} 条有路径的边: {random_edges}")
    # 标记需要删除的路径（去重）
    paths_to_remove = set()
    for edge in random_edges:
        if edge in edge_to_path:
            # 获取通过 edge 的所有路径
            paths = edge_to_path[edge]
            for path in paths:
                start, end, index = path[0], path[1], path[2]
                if (start, end) in candidate_path:
                    # 使用 set 确保唯一性
                    paths_to_remove.add((start, end, index))
    # 对 paths_to_remove 按 (start, end) 分组并对索引降序排序
    from collections import defaultdict
    grouped_paths = defaultdict(list)
    for start, end, index in paths_to_remove:
        grouped_paths[(start, end)].append(index)
    # 批量删除路径
    for (start, end), indices in grouped_paths.items():
        # 按降序排序索引
        indices.sort(reverse=True)
        for index in indices:
            if (start, end) in candidate_path:
                try:
                    del candidate_path[(start, end)][index]
                    print(f"删除路径索引 {index}，位于边 ({start}, {end})")
                except ValueError:
                    print(f"路径索引 {index} 不在 candidate_path 的边 ({start}, {end}) 中")
    if props.TE_solver == 'SSDO':
        algorithm = SSDO(props, env.G, candidate_path, edge_to_path)
    if props.mode == 'train':
        dm_list = env.simulator.train_hist.tms
    else:
        dm_list = env.simulator.test_hist.tms
    opt_list = env.simulator.test_hist.opts
    if props.failure_num =='0':
        result_save_path = os.path.join(RESULT_DIR, props.topo_name, props.TE_solver,"SSDO_Static", 'result.txt')
        time_save_path = os.path.join(RESULT_DIR, props.topo_name, props.TE_solver,"SSDO_Static", 'time.txt')
    else:
        result_save_path = os.path.join(RESULT_DIR,props.failure_num, props.topo_name, props.TE_solver, 'result.txt')
        time_save_path = os.path.join(RESULT_DIR,props.failure_num, props.topo_name, props.TE_solver, 'time.txt')
    ssdo_times = []
    result_list = []
    result_list_abs = []
    opt_list = env.simulator.test_hist.opts
    # 使用循环逐一处理任务
    for index, demands in enumerate(tqdm(dm_list, desc="Processing demands")):
        mlu0, path_routing_weight, sbso_time = algorithm.ssdo(demands, props.time_limit)
        # 将记录添加到列表
        ssdo_times.append(sbso_time)
        if props.mode == 'train':
            result_list_abs.append(mlu0)
        else:
            result_list.append(mlu0 / opt_list[index])
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
    opt_path = os.path.join(project_root, "Data", props.topo_name, "test", '20.opt')
    def ensure_dir_exists(file_path):
        directory = os.path.dirname(file_path)
        if not os.path.exists(directory):
            os.makedirs(directory)
    if props.mode == 'train':
        opt_path = os.path.join(project_root, "Data", props.topo_name, "train", '20.opt')
        print_to_txt(result_list_abs, opt_path)
    else:       
        ensure_dir_exists(result_save_path)
        print_to_txt(result_list, result_save_path)        
        ensure_dir_exists(time_save_path)
        print_to_txt(ssdo_times, time_save_path)
if __name__ == '__main__':
    props = parse_args(sys.argv[1:])
    benchmark(props)