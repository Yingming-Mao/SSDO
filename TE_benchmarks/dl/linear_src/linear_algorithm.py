
import time
import numpy as np
from .Route import RouteTool
from .linear_routing import Routing
from .utils import Get_peak_demand, dict_to_numpy_3d, numpy_3d_to_dict
from .utils import dict_to_numpy, create_submatrices, split_until_limit
import numpy as np
class linear_algorithm(object):

    def __init__(self, props, topo, candidate_path, edge_to_path):
        self.props = props
        self.routing = Routing(topo, candidate_path, edge_to_path,props)

    def solve_traffic_engineering(self):
        pass



class SSDO(linear_algorithm):
    """Sequential Source-Destination Optimization algorithm for Traffic Engineering."""

    def __init__(self, props, topo, candidate_path, edge_to_path):
        super(SSDO, self).__init__(props, topo, candidate_path, edge_to_path)
        self.etp=edge_to_path
        self.props=props
    def ssdo(self, demands,time_limit,init_ratio=None):
        peak_demand = demands
        path_time = time.time()
        if self.props.type== "sparse":
            mlu0, path_routing_weight0 = self.routing.rapid_programming_path(peak_demand, self.props.spread, 10000, tol=1e-6,init_ratio=init_ratio,time_limit=time_limit)
        else:
            s_matrix = self.routing.topology.capacity_matrix
            n_matrix = np.ones(s_matrix.shape, dtype=int)
            if init_ratio is None:
                f = self.routing.initialize_f()
            else:
                f=init_ratio
            mask_matrix = self.routing.mask_matrix
            mlu0,  path_routing_weight0 = RouteTool.lp_rapid(n_matrix, s_matrix, peak_demand.reshape(s_matrix.shape), s_matrix.shape[0],
                                            2000, f, mask_matrix,time_limit=time_limit, tol=1e-6)
        end_time = time.time()
        sbso_time = end_time - path_time
        return mlu0, path_routing_weight0,sbso_time



class POP(linear_algorithm):
    """Google's TE algorithm in the Jupiter DCN."""
    def __init__(self, props, topo, candidate_path, edge_to_path):
        super(POP, self).__init__(props, topo, candidate_path, edge_to_path)

    def pop(self, demands,pop_num):
        import time
        d_pop_list = create_submatrices(demands, pop_num)
        u_list = []
        p_times=[]
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import time
        # Parallel helper function
        def process_pop(d, routing, spread, pop_num):
            p_time = time.time()
            a, b = routing.traffic_engineering_pop(d, spread, pop_num)
            return b, time.time() - p_time
        # Parallel execution
        u_list = []
        p_times = []
        # Parallelize processing with a thread pool
        with ThreadPoolExecutor() as executor:
            # Submit tasks
            future_to_d = {
                executor.submit(process_pop, d, self.routing, self.props.spread, pop_num): d
                for d in d_pop_list
            }
            # Collect results
            for future in as_completed(future_to_d):
                b, elapsed_time = future.result()
                u_list.append(b)
                p_times.append(elapsed_time)

        from collections import Counter
        u_now1 = sum((Counter(d) for d in u_list), Counter())        
        mlu1=self.routing.get_MLU(demands,u_now1,)
        return mlu1, u_now1, max(p_times)
    
class LP(linear_algorithm):
    """Google's TE algorithm in the Jupiter DCN."""

    def __init__(self, props, topo, candidate_path, edge_to_path):
        super(LP, self).__init__(props, topo, candidate_path, edge_to_path)

    def lp(self, demands):
        peak_demand = demands

        s_matrix = self.routing.topology.capacity_matrix
        n_matrix = np.ones(s_matrix.shape, dtype=int)
        path_time = time.time()
        mask_matrix = self.routing.mask_matrix
        if self.props.type == "sparse":
            mlu1, u_now1 = self.routing.Spread_traffic_engineering(peak_demand, self.props.spread)
        else:
             mlu1, u_now1 = RouteTool.lp_by_gp(n_matrix, s_matrix, peak_demand.reshape(s_matrix.shape),
                                                          s_matrix.shape[0],mask_matrix)

        end_time = time.time()
        lp_time = end_time - path_time
        # path_routing_weight0=numpy_3d_to_dict(u_now1,self.routing.topology,self.routing.candidate_path)
        path_routing_weight0 = u_now1
        return mlu1, path_routing_weight0, lp_time
    def lp_top(self, demands,p):
        path_time = time.time()
        flat_demands = demands.flatten()
        top_p_count = int(len(flat_demands) * p / 100)
        top_p_indices = np.argsort(-flat_demands)[:top_p_count]  # Sort demands in descending order

        # Build the optimized demand matrix d_top_p
        d_top_p = np.zeros_like(demands)
        d_top_p[top_p_indices] = demands[top_p_indices]
        mlu1, u_now1 = self.routing.Spread_traffic_engineering(d_top_p, self.props.spread)
        mlu1=self.routing.get_MLU(demands,u_now1)
        end_time = time.time()
        lp_time = end_time - path_time
        return mlu1, u_now1, lp_time











