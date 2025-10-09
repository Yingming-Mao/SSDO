import copy
import random
from copy import deepcopy

import numpy as np
import gurobipy as grb
from collections import Counter, defaultdict
from TE_benchmarks.linear.linear_src.utils import restore_flattened_to_original
from TE_benchmarks.linear.linear_src.utils import Get_edge_to_path
from scipy.sparse import csr_matrix
import numpy as np
from scipy import sparse
import time
from collections import defaultdict
class Routing:
    def __init__(self, topology, candidate_path, edge_to_path,props):
        """Initialize the routing with the topology, candidate paths and edge.

        Args:
            topology: the network topology
            candidate_path: the candidate paths for each s-d pair
            edge_to_path: the mapping from edge to path
        """
        self.mask = None
        self.mask_3d = None
        self.spread = None
        self.f = None
        self.topology = topology
        self.candidate_path = candidate_path
        self.edge_to_path = edge_to_path
        # self.path_capacity = self.Get_path_capacity()
        self.mask_matrix = self.calculate_mask_matrix()
        
        

        # Construct SDtoPath and PathtoEdge matrices
        if props.type == "sparse":
            if props.TE_solver == "SSDO":
                self.PathtoEdge, self.SD_pair_to_row, self.edge_list,self.SDtoPath_dict,self.PathtoEdge_dict = self.construct_SDtoPath_and_PathtoEdge()
            
            N = self.topology.number_of_nodes()

            # Initialize 2D boolean mask indicating which positions correspond to actual edges in topology
            mask = np.zeros((N, N), dtype=bool)
            for i in range(N):
                for j in range(N):
                    if self.topology.has_edge(i, j):
                        mask[i, j] = True

            # Save mask for subsequent restoration
            self.uti_restore = mask

            # Filter invalid edges in self.C based on mask
            self.C = self.topology.capacity_matrix[mask]
            # self.C_r = np.reciprocal(self.C)
            a = []
            for i in self.C:
                a.append(1/i)
            self.C_r = np.array(a)
        else:
            pass
            


            
    def get_MLU(self,demands,u_now1):
        util=[]
        N=int(np.sqrt(demands.size))
        demands.resize((N,N))
        for edge in self.topology.edges:
            util.append(sum(
                            u_now1[f'w_{src}_{dst}_{k}'] * demands[src][dst] for (src, dst, k) in self.edge_to_path[edge]
                        )/self.topology.edges[edge]['capacity'])
        
        mlu1=max(util)
        return mlu1

    def calculate_mask_matrix(self):
        N = self.topology.number_of_nodes()
        if self.candidate_path is None:
            # If candidate_path is empty, set mask_matrix to all-ones matrix
            return np.ones((N, N, N), dtype=float)
        # Otherwise calculate mask_matrix
        mask_matrix = np.zeros((N, N, N), dtype=float)
        for (i, j), paths in self.candidate_path.items():
            for path in paths:
                if len(path) == 2:
                    mask_matrix[i, j, j] = 1
                if len(path) >= 4:
                    continue
                for k in path[1:-1]:  
                    mask_matrix[i, j, k] = 1
        return mask_matrix

    def renew(self):
        """
        Generate all possible paths for each (i, j) pair, including direct paths and one-hop paths through an intermediate node.

        Args:
            topology: An object that contains the network topology, specifically the adjacency information.

        Returns:
            valid_paths: A defaultdict containing all valid paths for each (i, j) pair.
        """
        N = self.topology.number_of_nodes()
        n_matrix = self.topology.capacity_matrix()
        self.candidate_path = defaultdict(list)
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                if n_matrix[i, j] != 0:
                    self.candidate_path[(i, j)].append([i, j])

                # Add one-hop paths
                for k in range(N):
                    if k != i and k != j:
                        if n_matrix[i, k] != 0 and n_matrix[k, j] != 0:
                            self.candidate_path[(i, j)].append([i, k, j])
        self.path_capacity = self.Get_path_capacity()
        self.edge_to_path = Get_edge_to_path(self.topology, self.candidate_path)

    def MLU_traffic_engineering(self, demands):
        """Compute the traffic engineering solutions for multiple demands to minimize the worst-case MLU.

        Args:
            demands: the traffic demands, shape: (demand_number, number_of_nodes * number_of_nodes)
        """
        if self.candidate_path == None:
            self.renew()
        for i in range(len(demands)):
            demands[i] = demands[i].reshape((self.topology.number_of_nodes(), self.topology.number_of_nodes()))
        m = grb.Model('traffic_engineering_grb')
        m.Params.OutputFlag = 0
        mlu = m.addVar(lb=0, vtype=grb.GRB.CONTINUOUS, name='mlu')
        name_path_weight = [f'w_{i}_{j}_{k}'
                            for i in range(self.topology.number_of_nodes())
                            for j in range(self.topology.number_of_nodes())
                            if j != i
                            for k in range(len(self.candidate_path[(i, j)]))
                            ]
        path_weight = m.addVars(name_path_weight, lb=0, ub=1, vtype=grb.GRB.CONTINUOUS, name='path_weight')

        # the sum of the routing weights of the candidate paths for each s-d pair should be 1
        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{i}_{j}_{k}'] for k in range(len(self.candidate_path[(i, j)]))
            ) == 1
            for i in range(self.topology.number_of_nodes())
            for j in range(self.topology.number_of_nodes())
            if j != i
        )

        for demand in demands:
            m.addConstrs(
                grb.quicksum(
                    path_weight[f'w_{src}_{dst}_{k}'] * demand[src][dst] for (src, dst, k) in self.edge_to_path[edge]
                ) <= mlu * self.topology.edges[edge]['capacity']
                for edge in self.topology.edges
            )

        m.setObjective(mlu, grb.GRB.MINIMIZE)
        m.optimize()
        if m.status == grb.GRB.Status.OPTIMAL:
            solution = m.getAttr('x', path_weight)
            path_weight_routing = {}
            for w_name in name_path_weight:
                path_weight_routing[w_name] = solution[w_name]
            return m.objVal, path_weight_routing
        else:
            print('No solution')

    def rapid_programming_path(self, demand, spread, epoch, tol=1e-7):
        N = self.topology.number_of_nodes()

        self.f = self.initialize_flow_split_matrix_with_numpy()  
        self.calculate_flatten_mask()
        self.spread = spread

        if demand.shape != (N, N):
            demand = demand.reshape((N, N))

        bandwidth_matrix = self.topology.capacity_matrix
        traffic_matrix = demand

        # Calculate initial bandwidth utilization
        utilization,utilization_1 = self.calculate_bandwidth_utilization_path(traffic_matrix)
        utilization[bandwidth_matrix == 0] = 0
        SD_pair_to_row = self.SD_pair_to_row
        opt = np.max(utilization_1)
        for count in range(epoch):
            rounded_utilization = np.round(utilization, 6)
            max_value = np.max(rounded_utilization)
            max_indices = np.argwhere(rounded_utilization == max_value)
            pairs = self.get_communication_pairs_for_high_bandwidth_edges(max_indices)
            for i, j in pairs:
                row_idx = SD_pair_to_row[(i, j)]  
                
                now_path_list=self.SDtoPath_dict[row_idx]
                if len(now_path_list)==1 :

                    continue
                f_slice = self.f[self.mask_3d]

                flow_on_path_now=f_slice[now_path_list]*traffic_matrix[i, j]
                for index,iss in enumerate(now_path_list):
                    edge_list=self.PathtoEdge_dict[iss]
                    utilization_1[edge_list]=utilization_1[edge_list]-flow_on_path_now[index]*self.C_r[edge_list]
                    
                u_max_prime = np.max(utilization_1)

                utilization[self.uti_restore] = utilization_1
                if demand[i, j] == 0:
                    f_ij = np.zeros(len(self.candidate_path[(i, j)]))
                else:
                    f_ij = self.update_f_path(utilization, u_max_prime, i, j, demand)
                
                if f_ij.sum() >= 1:
                    optimal_u = self.binary_search_optimal_u(utilization, self.update_f_path, i, j, demand, tol=tol)
                    if demand[i, j] == 0:
                        f_ij = np.zeros(len(self.candidate_path[(i, j)]))
                    else:
                        f_ij = self.update_f_path(utilization, optimal_u, i, j, demand)

                    if f_ij.sum() == 0:
                        f_ij = np.zeros(len(f_ij))
                    else:
                        f_ij = f_ij / f_ij.sum()  
                    self.f[i, j, :len(f_ij)] = f_ij

                    f_slice = self.f[self.mask_3d]
                    for index,iis in enumerate(now_path_list) :
                        edge_list=self.PathtoEdge_dict[iis]
                        flow_on_path_now=f_slice[now_path_list]*traffic_matrix[i, j]
                        utilization_1[edge_list]=utilization_1[edge_list]+flow_on_path_now[index]*self.C_r[edge_list]
                    utilization[self.uti_restore] = utilization_1
                else:
                    optimal_u = self.binary_search_optimal_u(utilization, self.update_f_path, i, j, demand,
                                                             upper_bound=opt,
                                                             lower_bound=u_max_prime, target_sum=1, tol=tol)
                    if demand[i, j] == 0:
                        f_ij = np.zeros(len(self.candidate_path[(i, j)]))
                    else:
                        f_ij = self.update_f_path(utilization, optimal_u, i, j, demand)

                    if f_ij.sum() == 0:
                        f_ij = np.zeros(len(f_ij))
                    else:
                        f_ij = f_ij / f_ij.sum()  
                    self.f[i, j, :len(f_ij)] = f_ij
                    f_slice = self.f[self.mask_3d]
                    
                    for index,iis in enumerate(now_path_list) :
                        edge_list=self.PathtoEdge_dict[iis]

                        flow_on_path_now=f_slice[now_path_list]*traffic_matrix[i, j]
                        utilization_1[edge_list]=utilization_1[edge_list]+flow_on_path_now[index]*self.C_r[edge_list]
                        # print(flow_on_path_now[index]/self.C[edge_list])
                    utilization[self.uti_restore] = utilization_1
                time_3=time.time()

            if opt - np.max(utilization) <= tol * 10:
                break

            opt = np.max(utilization)

        utilization,utilization_1 = self.calculate_bandwidth_utilization_path(traffic_matrix)

        max_value = np.max(utilization)

        max_value = np.max(utilization)
        max_indices = np.argwhere(utilization == max_value)
        return max_value, self.f




    



    def rapid_programming(self, demand, spread, epoch, tol=1e-7, track_opt_changes=False):
        N = self.topology.number_of_nodes()
        f = self.initialize_f()
        min_f = f
        self.spread = spread

        # Ensure demand matrix is reshaped correctly
        demand = demand.reshape((N, N)) if demand.shape != (N, N) else demand

        bandwidth_matrix = self.topology.capacity_matrix
        traffic_matrix = demand
        utilization = self.calculate_bandwidth_utilization(f, traffic_matrix, bandwidth_matrix)

        opt = np.max(utilization)
        change_tag, min_opt = 0, opt


        # If tracking opt changes, initialize a list to store opt values and iteration times
        opt_changes = [] if track_opt_changes else None
        iteration_times = [] if track_opt_changes else None

        # Record start time
        start_time = time.time()

        for count in range(epoch):
            max_value = np.max(np.round(utilization, 8))
            pairs = self.get_start_end_array(np.argwhere(np.round(utilization, 8) == max_value))

            for i, j in pairs:

                no_i, no_j = np.arange(N) != i, np.arange(N) != j
                # Reduce utilization for pair i, j
                utilization[i, no_i] -= traffic_matrix[i, j] * f[i, j, no_i] / (bandwidth_matrix[i, no_i]+ 1e-5)
                utilization[no_j, j] -= traffic_matrix[i, j] * f[i, j, no_j] / (bandwidth_matrix[no_j, j]+ 1e-5)
                # utilization[bandwidth_matrix == 0] = 0
                u_max_prime = max(np.max(utilization[i, no_i]), np.max(utilization[no_j, j]))
                f_ij = self.update_f(utilization, u_max_prime, i, j, demand)
                if f_ij.sum() >= 1:
                    optimal_u = self.binary_search_optimal_u(utilization, self.update_f, i, j, demand, tol=tol*10)
                    f_ij = self.update_f(utilization, optimal_u, i, j, demand) / f_ij.sum()
                else:
                    optimal_u = self.binary_search_optimal_u(utilization, self.update_f, i, j, demand, upper_bound=opt,
                                                             lower_bound=u_max_prime, target_sum=1, tol=tol*10)
                    f_ij = self.update_f(utilization, optimal_u, i, j, demand) / (f_ij.sum() or 1)

                f[i, j, :] = f_ij / (f_ij.sum() or 1) if f_ij.sum() != 0 else np.zeros_like(f_ij)
                if np.min(f) < 0:
                    # print(1)  # Commented out debug output
                    pass
                # Revert utilization changes for updated f_ij
                utilization[i, no_i] += traffic_matrix[i, j] * f[i, j, no_i] / (bandwidth_matrix[i, no_i] + 1e-5)
                utilization[no_j, j] += traffic_matrix[i, j] * f[i, j, no_j] / (bandwidth_matrix[no_j, j] + 1e-5)
            # print(f"opt:{opt},mlu:{np.max(utilization)}")
            opt0 = np.max(utilization)
            if track_opt_changes:
                elapsed_time = time.time() - start_time  
                opt_changes.append((count, opt0))
                iteration_times.append((count, elapsed_time))  
            if opt - np.max(utilization) <= tol:
                if np.max(utilization) <= min_opt:
                    min_opt = np.max(utilization)
                    min_f = copy.deepcopy(f)
                change_tag += 1
                if change_tag >= 0:
                    break

                # Select max utilization pairs for swap optimization
                max_indices = np.argwhere(np.round(utilization, 6) == np.max(np.round(utilization, 6)))
                most_frequent_start = np.bincount(max_indices[:, 0]).argmax()
                matching_rows = max_indices[max_indices[:, 0] == most_frequent_start]

                selected_values = random.sample(list(matching_rows), min(2, len(matching_rows)))
                if len(selected_values) == 2:
                    i, j, k = selected_values[0][0], selected_values[0][1], selected_values[1][1]
                    no_i = np.arange(N) != i
                    no_j = np.arange(N) != i
                    no_k = np.arange(N) != k

                    # Adjust utilization for pairs (i,j) and (i,k)
                    for x, j0, no_j0 in [(i, j, no_j), (i, k, no_k)]:
                        utilization[i, no_i] -= traffic_matrix[i, j0] * f[i, j0, no_i] / (
                                    bandwidth_matrix[i, no_i] + 1e-10)
                        utilization[no_j0, j0] -= traffic_matrix[i, j0] * f[i, j0, no_j0] / (
                                    bandwidth_matrix[no_j0, j0] + 1e-10)


                    # Swap f values
                    temp1, temp2 = f[i, j, j], f[i, k, k]
                    f[i, j, j], f[i, k, k] = f[i, j, k], f[i, k, j]
                    f[i, j, k], f[i, k, j] = temp1, temp2

                    for x, j0, no_j0 in [(i, j, no_j), (i, k, no_k)]:
                        utilization[i, no_i] += traffic_matrix[i, j0] * f[i, j0, no_i] / (
                                bandwidth_matrix[i, no_i] + 1e-10)
                        utilization[no_j0, j0] += traffic_matrix[i, j0] * f[i, j0, no_j0] / (
                                bandwidth_matrix[no_j0, j0] + 1e-10)

            opt = np.max(utilization)



        # Final utilization
        utilization = self.calculate_bandwidth_utilization(min_f, demand, bandwidth_matrix)



        # Record end time

        return np.max(utilization), min_f



    def Spread_traffic_engineering(self, demand, Spread):
        """Compute the traffic engineering solutions for a single demand to minimize the worst-case MLU with Google's hedging mechanism.

        Args:
            demand: the traffic demand, shape: (number_of_nodes * number_of_nodes)
            Spread: the spread factor
        """
        if self.candidate_path == None:
            self.renew()
        if demand.shape != (self.topology.number_of_nodes(), self.topology.number_of_nodes()):
            demand = demand.reshape((self.topology.number_of_nodes(), self.topology.number_of_nodes()))
        else:
            demand = demand
        m = grb.Model('traffic_engineering_grb')
        m.Params.OutputFlag = 0

        mlu = m.addVar(lb=0, vtype=grb.GRB.CONTINUOUS, name='mlu')
        name_path_weight = [f'w_{i}_{j}_{k}'
                            for i in range(self.topology.number_of_nodes())
                            for j in range(self.topology.number_of_nodes())
                            if j != i
                            for k in range(len(self.candidate_path[(i, j)]))
                            ]
        path_weight = m.addVars(name_path_weight, lb=0, ub=1, vtype=grb.GRB.CONTINUOUS, name='path_weight')

        for i in range(self.topology.number_of_nodes()):
            for j in range(self.topology.number_of_nodes()):
                if demand[i, j] == 0 and i != j:
                    m.addConstr(
                        (path_weight[f'w_{i}_{j}_{0}'] == 1 ))
                       
                    m.addConstrs(
                        (path_weight[f'w_{i}_{j}_{k}'] == 0 for k in range(1,len(self.candidate_path[(i, j)]))),
                        name=f"constr_{i}_{j}"
                    )
        
        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{i}_{j}_{k}'] for k in range(len(self.candidate_path[(i, j)]))
            ) == 1
            for i in range(self.topology.number_of_nodes())
            for j in range(self.topology.number_of_nodes())
            if j != i 
        )
        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{src}_{dst}_{k}'] * demand[src][dst] for (src, dst, k) in self.edge_to_path[edge]
            ) <= mlu * self.topology.edges[edge]['capacity']
            for edge in self.topology.edges
        )
        m.setObjective(mlu, grb.GRB.MINIMIZE)
        m.Params.TimeLimit = 2000
        m.optimize()

        if m.status == grb.GRB.Status.OPTIMAL:
            solution = m.getAttr('x', path_weight)
            path_weight_routing = {}
            for w_name in name_path_weight:
                path_weight_routing[w_name] = solution[w_name]
            return m.objVal, path_weight_routing
        else:
            path_weight_routing = {}
            for i in range(self.topology.number_of_nodes()):
                for j in range(self.topology.number_of_nodes()):
                    if i!=j:
                        path_weight_routing[f'w_{i}_{j}_{0}'] = 1
                        for k in range(1,len(self.candidate_path[(i, j)])):
                            path_weight_routing[f'w_{i}_{j}_{k}'] = 0
                    
            return 0 ,path_weight_routing
    
    
            
    def traffic_engineering_pop(self, demand, Spread,pop_num):
        """Compute the traffic engineering solutions for a single demand to minimize the worst-case MLU with Google's hedging mechanism.

        Args:
            demand: the traffic demand, shape: (number_of_nodes * number_of_nodes)
            Spread: the spread factor
        """
        if self.candidate_path == None:
            self.renew()
        if demand.shape != (self.topology.number_of_nodes(), self.topology.number_of_nodes()):
            demand = demand.reshape((self.topology.number_of_nodes(), self.topology.number_of_nodes()))
        else:
            demand = demand
        m = grb.Model('traffic_engineering_grb')
        m.Params.OutputFlag = 0

        mlu = m.addVar(lb=0, vtype=grb.GRB.CONTINUOUS, name='mlu')
        name_path_weight = [f'w_{i}_{j}_{k}'
                            for i in range(self.topology.number_of_nodes())
                            for j in range(self.topology.number_of_nodes())
                            if j != i
                            for k in range(len(self.candidate_path[(i, j)]))
                            ]
        
        path_weight = m.addVars(name_path_weight, lb=0, ub=1, vtype=grb.GRB.CONTINUOUS, name='path_weight')
        for i in range(self.topology.number_of_nodes()):
            for j in range(self.topology.number_of_nodes()):
                if i != j:
                    if demand[i, j] == 0 and i != j:
                        m.addConstrs(
                            (path_weight[f'w_{i}_{j}_{k}'] == 0 for k in range(len(self.candidate_path[(i, j)]))),
                            name=f"constr_{i}_{j}"
                        )

        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{i}_{j}_{k}'] for k in range(len(self.candidate_path[(i, j)]))
            ) == 1
            for i in range(self.topology.number_of_nodes())
            for j in range(self.topology.number_of_nodes())
            if j != i and demand[i,j]>0
        )
        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{src}_{dst}_{k}'] * demand[src][dst] for (src, dst, k) in self.edge_to_path[edge]
            ) <= mlu * self.topology.edges[edge]['capacity']/pop_num
            for edge in self.topology.edges
        )

        m.setObjective(mlu, grb.GRB.MINIMIZE)
        m.optimize()
        m.Params.TimeLimit = 1000 

        if m.status == grb.GRB.Status.OPTIMAL:
            solution = m.getAttr('x', path_weight)
            path_weight_routing = {}
            for w_name in name_path_weight:
                path_weight_routing[w_name] = solution[w_name]
            return m.objVal, path_weight_routing
        else:
            print('No solution')


    def Spread_traffic_engineering_demands(self, demands, Spread):
        """Compute the traffic engineering solutions for a single demand to minimize the worst-case MLU with Google's hedging mechanism.

        Args:
            demand: the traffic demand, shape: (number_of_nodes * number_of_nodes)
            Spread: the spread factor
        """

        for i, demand in enumerate(demands):
            if demand.shape != (self.topology.number_of_nodes(), self.topology.number_of_nodes()):
                demands[i] = demand.reshape((self.topology.number_of_nodes(), self.topology.number_of_nodes()))
            else:
                demands[i] = demand
        m = grb.Model('traffic_engineering_grb')
        # m.Params.OutputFlag = 0

        mlu = m.addVar(lb=0, vtype=grb.GRB.CONTINUOUS, name='mlu')
        name_path_weight = [f'w_{i}_{j}_{k}'
                            for i in range(self.topology.number_of_nodes())
                            for j in range(self.topology.number_of_nodes())
                            if j != i
                            for k in range(len(self.candidate_path[(i, j)]))
                            ]
        path_weight = m.addVars(name_path_weight, lb=0, ub=1, vtype=grb.GRB.CONTINUOUS, name='path_weight')

        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{i}_{j}_{k}'] for k in range(len(self.candidate_path[(i, j)]))
            ) == 1
            for i in range(self.topology.number_of_nodes())
            for j in range(self.topology.number_of_nodes())
            if j != i
        )
        for demand in demands:
            m.addConstrs(
                grb.quicksum(
                    path_weight[f'w_{src}_{dst}_{k}'] * demand[src][dst] for (src, dst, k) in self.edge_to_path[edge]
                ) <= mlu * self.topology.edges[edge]['capacity']
                for edge in self.topology.edges
            )

        m.setObjective(mlu, grb.GRB.MINIMIZE)
        m.optimize()

        if m.status == grb.GRB.Status.OPTIMAL:
            solution = m.getAttr('x', path_weight)
            path_weight_routing = {}
            for w_name in name_path_weight:
                path_weight_routing[w_name] = solution[w_name]
            return m.objVal, path_weight_routing
        else:
            print('No solution')

    def dual_oblivious_traffic_engineering(self, demands):
        """Compute the traffic engineering solutions in the oblivious model"""
        if self.candidate_path == None:
            self.renew()
        m = grb.Model('dual_traffic_engineering_grb')
        m.Params.OutputFlag = 0
        ratio = m.addVar(lb=0, vtype=grb.GRB.CONTINUOUS, name='obli_ratio')

        edge_dict = {}
        edge_list = []

        for edge in self.topology.edges:
            edge_list.append(edge)

        edge_src_dst_to_k = {}
        for l in range(self.topology.number_of_edges()):
            for (src, dst, k) in self.edge_to_path[edge_list[l]]:
                if (l, src, dst) not in edge_src_dst_to_k:
                    edge_src_dst_to_k[(l, src, dst)] = [k]
                else:
                    edge_src_dst_to_k[(l, src, dst)].append(k)

        for i in range(self.topology.number_of_edges()):
            edge_dict[edge_list[i]] = i
        # Network Configuration
        name_path_weight = [f'w_{i}_{j}_{k}'
                            for i in range(self.topology.number_of_nodes())
                            for j in range(self.topology.number_of_nodes())
                            if j != i
                            for k in range(len(self.candidate_path[(i, j)]))
                            ]
        path_weight = m.addVars(name_path_weight, lb=0, ub=1, vtype=grb.GRB.CONTINUOUS, name='path_weight')

        # split ratio on ratio, more detial in Making Intra-Domain Routing Robust to Changing
        name_f_dict = [f'f_{l}_{i}_{j}'
                       for l in range(self.topology.number_of_edges())
                       for i in range(self.topology.number_of_nodes())
                       for j in range(self.topology.number_of_nodes())
                       if j != i
                       ]
        f_dict = m.addVars(name_f_dict, lb=0, vtype=grb.GRB.CONTINUOUS, name='f_dict')

        # pi in Making Intra-Domain Routing Robust to Changing
        name_pi = [f'pi_{i}_{j}'
                   for i in range(self.topology.number_of_edges())
                   for j in range(self.topology.number_of_edges())]
        pi = m.addVars(name_pi, lb=0, vtype=grb.GRB.CONTINUOUS, name='pi')

        # p in Making Intra-Domain Routing Robust to Changing
        name_p = [f'p_{i}_{j}_{l}'
                  for i in range(self.topology.number_of_nodes())
                  for j in range(self.topology.number_of_nodes())
                  for l in range(self.topology.number_of_edges())]
        p = m.addVars(name_p, lb=0, vtype=grb.GRB.CONTINUOUS, name='p')

        # Network configuration constraints
        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{i}_{j}_{k}'] for k in range(len(self.candidate_path[(i, j)]))
            ) == 1
            for i in range(self.topology.number_of_nodes())
            for j in range(self.topology.number_of_nodes())
            if j != i
        )

        # put the path split on edge
        for l in range(self.topology.number_of_edges()):
            for i in range(self.topology.number_of_nodes()):
                for j in range(self.topology.number_of_nodes()):
                    if (l, i, j) in edge_src_dst_to_k.keys():
                        m.addConstr(
                            f_dict[f'f_{l}_{i}_{j}'] == grb.quicksum(
                                path_weight[f'w_{i}_{j}_{k}'] for k in edge_src_dst_to_k[(l, i, j)])
                        )

        # first constraint in Making Intra-Domain Routing Robust to Changing
        for l in range(self.topology.number_of_edges()):
            m.addConstr(
                grb.quicksum(self.topology.edges[edge_list[j]]['capacity'] * pi[f'pi_{l}_{j}'] for j in
                             range(self.topology.number_of_edges())) <= ratio
            )

        # second constraint in Making Intra-Domain Routing Robust to Changing
        for l in range(self.topology.number_of_edges()):
            for i in range(self.topology.number_of_nodes()):
                for j in range(self.topology.number_of_nodes()):
                    if i != j:
                        if f'f_{l}_{i}_{j}' in f_dict:
                            m.addConstr(
                                f_dict[f'f_{l}_{i}_{j}'] <= p[f'p_{i}_{j}_{l}'] * self.topology.edges[edge_list[l]][
                                    'capacity']
                            )

        # third constraint in Making Intra-Domain Routing Robust to Changing
        for l in range(self.topology.number_of_edges()):
            for i in range(self.topology.number_of_nodes()):
                for e in range(self.topology.number_of_edges()):
                    # edge_list[e][0] is the ToTE_src node of edge
                    # edge_list[e][1] is the dst node of edge
                    m.addConstr(
                        pi[f'pi_{l}_{e}'] + p[f'p_{i}_{edge_list[e][0]}_{l}'] - p[f'p_{i}_{edge_list[e][1]}_{l}'] >= 0
                    )

        # fifth constraint in Making Intra-Domain Routing Robust to Changing
        for l in range(self.topology.number_of_edges()):
            for i in range(self.topology.number_of_nodes()):
                m.addConstr(p[f'p_{i}_{i}_{l}'] == 0)

        # fourth and sixth constraint is in addVars lb.

        m.setObjective(ratio, grb.GRB.MINIMIZE)
        m.optimize()
        if m.status == grb.GRB.Status.OPTIMAL:
            solution = m.getAttr('x', path_weight)
            return m.objVal, solution
        else:
            print('No solution')

    def dual_cope_traffic_engineering(self, demands, predict_dms, beta):
        if self.candidate_path == None:
            self.renew()
        for idx, demand in enumerate(predict_dms):
            predict_dms[idx] = demand.reshape(self.topology.number_of_nodes(), self.topology.number_of_nodes())
        oblivious_ratio, _ = self.dual_oblivious_traffic_engineering(demands)
        plenalty_ratio = beta * oblivious_ratio
        m = grb.Model('dual_traffic_engineering_grb')
        m.Params.OutputFlag = 0
        ratio = m.addVar(lb=0, vtype=grb.GRB.CONTINUOUS, name='obli_ratio')

        edge_dict = {}
        edge_list = []

        for edge in self.topology.edges:
            edge_list.append(edge)

        edge_src_dst_to_k = {}
        for l in range(self.topology.number_of_edges()):
            for (src, dst, k) in self.edge_to_path[edge_list[l]]:
                if (l, src, dst) not in edge_src_dst_to_k:
                    edge_src_dst_to_k[(l, src, dst)] = [k]
                else:
                    edge_src_dst_to_k[(l, src, dst)].append(k)

        for i in range(self.topology.number_of_edges()):
            edge_dict[edge_list[i]] = i
        # Network Configuration
        name_path_weight = [f'w_{i}_{j}_{k}'
                            for i in range(self.topology.number_of_nodes())
                            for j in range(self.topology.number_of_nodes())
                            if j != i
                            for k in range(len(self.candidate_path[(i, j)]))
                            ]
        path_weight = m.addVars(name_path_weight, lb=0, ub=1, vtype=grb.GRB.CONTINUOUS, name='path_weight')

        # split ratio on ratio, more detial in Making Intra-Domain Routing Robust to Changing
        name_f_dict = [f'f_{l}_{i}_{j}'
                       for l in range(self.topology.number_of_edges())
                       for i in range(self.topology.number_of_nodes())
                       for j in range(self.topology.number_of_nodes())
                       if j != i
                       ]
        f_dict = m.addVars(name_f_dict, lb=0, vtype=grb.GRB.CONTINUOUS, name='f_dict')

        # pi in Making Intra-Domain Routing Robust to Changing
        name_pi = [f'pi_{i}_{j}'
                   for i in range(self.topology.number_of_edges())
                   for j in range(self.topology.number_of_edges())]
        pi = m.addVars(name_pi, lb=0, vtype=grb.GRB.CONTINUOUS, name='pi')

        # p in Making Intra-Domain Routing Robust to Changing
        name_p = [f'p_{i}_{j}_{l}'
                  for i in range(self.topology.number_of_nodes())
                  for j in range(self.topology.number_of_nodes())
                  for l in range(self.topology.number_of_edges())]
        p = m.addVars(name_p, lb=0, vtype=grb.GRB.CONTINUOUS, name='p')

        # Network configuration constraints
        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{i}_{j}_{k}'] for k in range(len(self.candidate_path[(i, j)]))
            ) == 1
            for i in range(self.topology.number_of_nodes())
            for j in range(self.topology.number_of_nodes())
            if j != i
        )

        # put the path split on edge
        for l in range(self.topology.number_of_edges()):
            for i in range(self.topology.number_of_nodes()):
                for j in range(self.topology.number_of_nodes()):
                    if (l, i, j) in edge_src_dst_to_k.keys():
                        m.addConstr(
                            f_dict[f'f_{l}_{i}_{j}'] == grb.quicksum(
                                path_weight[f'w_{i}_{j}_{k}'] for k in edge_src_dst_to_k[(l, i, j)])
                        )

        # first constraint in Making Intra-Domain Routing Robust to Changing
        for l in range(self.topology.number_of_edges()):
            m.addConstr(
                grb.quicksum(self.topology.edges[edge_list[j]]['capacity'] * pi[f'pi_{l}_{j}'] for j in
                             range(self.topology.number_of_edges())) <= plenalty_ratio
            )

        # second constraint in Making Intra-Domain Routing Robust to Changing
        for l in range(self.topology.number_of_edges()):
            for i in range(self.topology.number_of_nodes()):
                for j in range(self.topology.number_of_nodes()):
                    if i != j:
                        if f'f_{l}_{i}_{j}' in f_dict:
                            m.addConstr(
                                f_dict[f'f_{l}_{i}_{j}'] <= p[f'p_{i}_{j}_{l}'] * self.topology.edges[edge_list[l]][
                                    'capacity']
                            )

        # third constraint in Making Intra-Domain Routing Robust to Changing
        for l in range(self.topology.number_of_edges()):
            for i in range(self.topology.number_of_nodes()):
                for e in range(self.topology.number_of_edges()):
                    # edge_list[e][0] is the ToTE_src node of edge
                    # edge_list[e][1] is the dst node of edge
                    m.addConstr(
                        pi[f'pi_{l}_{e}'] + p[f'p_{i}_{edge_list[e][0]}_{l}'] - p[f'p_{i}_{edge_list[e][1]}_{l}'] >= 0
                    )

        # fifth constraint in Making Intra-Domain Routing Robust to Changing
        for l in range(self.topology.number_of_edges()):
            for i in range(self.topology.number_of_nodes()):
                m.addConstr(p[f'p_{i}_{i}_{l}'] == 0)

        for demand in predict_dms:
            m.addConstrs(
                grb.quicksum(
                    path_weight[f'w_{src}_{dst}_{k}'] * demand[src][dst] for (src, dst, k) in self.edge_to_path[edge]
                ) <= ratio * self.topology.edges[edge]['capacity']
                for edge in self.topology.edges
            )

        m.setObjective(ratio, grb.GRB.MINIMIZE)
        m.optimize()
        if m.status == grb.GRB.Status.OPTIMAL:
            solution = m.getAttr('x', path_weight)
            return m.objVal, solution
        else:
            print('No solution')

    def Get_path_capacity(self):
        """Get the capacity of the paths."""
        if self.candidate_path == None:
            self.renew()
        path_capacity = {}
        import pdb;pdb.set_trace()

        for src in range(self.topology.number_of_nodes()):
            for dst in range(self.topology.number_of_nodes()):
                if dst != src:
                    for index, path in enumerate(self.candidate_path[(src, dst)]):
                        path_capacity[(src, dst, index)] = min([self.topology.edges[(path[i], path[i + 1])]['capacity'] \
                                                                for i in range(len(path) - 1)])
        return path_capacity

    def Get_MLU(self, path_weights, demand):
        """Get the MLU of the traffic engineering solution.

        Args:
            path_weights: the routing weights of the paths
            demand: the traffic demand, shape: (number_of_nodes * number_of_nodes)
        """
        if self.candidate_path == None:
            self.renew()
        if demand.shape != (self.topology.number_of_nodes(), self.topology.number_of_nodes()):
            demand = demand.reshape((self.topology.number_of_nodes(), self.topology.number_of_nodes()))
        mlu = 0
        for edge in self.topology.edges:
            edge_lu = 0
            for (src, dst, k) in self.edge_to_path[edge]:
                try:
                    edge_lu += path_weights[f'w_{src}_{dst}_{k}'] * demand[src][dst] / float( self.topology.edges[edge]['capacity'])
                except KeyError as e:
                    print(f"KeyError: {e} not found in path_weights")
                    # You can also take other actions as needed, such as skipping this step, using a default value, or terminating the program

                edge_lu += path_weights[f'w_{src}_{dst}_{k}'] * demand[src][dst] / float(
                    self.topology.edges[edge]['capacity'])
            mlu = max(mlu, edge_lu)
        return mlu

    def Spread_traffic_engineering_link_faliure(self, demand, Spread, link_faliure_list):
        """Compute the traffic engineering solutions for fault-aware traffic engineering

        Args:
            demand: the traffic demand, shape: (number_of_nodes * number_of_nodes)
            Spread: the spread factor
            link_faliure_list: the list of failed links
        """
        if self.candidate_path == None:
            self.renew()
        if demand.shape != (self.topology.number_of_nodes(), self.topology.number_of_nodes()):
            demand = demand.reshape((self.topology.number_of_nodes(), self.topology.number_of_nodes()))
        else:
            demand = demand
        m = grb.Model('traffic_engineering_grb')
        m.Params.OutputFlag = 0
        name_path_weight = [f'w_{i}_{j}_{k}'
                            for i in range(self.topology.number_of_nodes())
                            for j in range(self.topology.number_of_nodes())
                            if j != i
                            for k in range(len(self.candidate_path[(i, j)]))
                            ]
        path_weight = m.addVars(name_path_weight, lb=0, ub=1, vtype=grb.GRB.CONTINUOUS, name='path_weight')
        mlu = m.addVar(lb=0, vtype=grb.GRB.CONTINUOUS, name='mlu')
        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{i}_{j}_{k}'] for k in range(len(self.candidate_path[(i, j)]))
            ) == 1
            for i in range(self.topology.number_of_nodes())
            for j in range(self.topology.number_of_nodes())
            if j != i
        )
        m.addConstrs(
            grb.quicksum(
                path_weight[f'w_{src}_{dst}_{k}'] * demand[src][dst] for (src, dst, k) in self.edge_to_path[edge]
            ) <= mlu * self.topology.edges[edge]['capacity']
            for edge in self.topology.edges
        )

        faliure_od_dict = {}
        for edge_id in link_faliure_list:
            # print(list(self.topology.edges)[edge_id])
            for (src, dst, k) in self.edge_to_path[list(self.topology.edges)[edge_id]]:
                # print((ToTE_src,dst,k))
                faliure_od_dict[(src, dst)] = True
                m.addConstr(
                    path_weight[f'w_{src}_{dst}_{k}'] == 0
                )

        m.addConstrs(
            path_weight[f'w_{i}_{j}_{k}'] * (Spread * grb.quicksum(
                self.path_capacity[(i, j, k)] for k in range(len(self.candidate_path[(i, j)]))
            )) <=
            self.path_capacity[(i, j, k)]
            for i in range(self.topology.number_of_nodes())
            for j in range(self.topology.number_of_nodes())
            if j != i and not faliure_od_dict.get((i, j), False)
            for k in range(len(self.candidate_path[(i, j)]))
        )

        m.setObjective(mlu, grb.GRB.MINIMIZE)
        m.optimize()
        if m.status == grb.GRB.Status.OPTIMAL:
            solution = m.getAttr('x', path_weight)
            path_weight_routing = {}
            for w_name in name_path_weight:
                path_weight_routing[w_name] = solution[w_name]
            return m.objVal, path_weight_routing
        else:
            print('No solution')

    def initialize_f(self):
        N = self.topology.number_of_nodes()
        capacity_matrix = self.topology.capacity_matrix
        f = np.zeros((N, N, N), dtype=float)

        if self.candidate_path is None:
            # When candidate_path is empty, generate possible paths
            for i in range(N):
                for j in range(N):
                    if i == j:
                        continue
                    elif capacity_matrix[i, j] != 0:
                        f[i, j, j] = 1  # Direct path
                    else:
                        for k in range(N):
                            if capacity_matrix[i, k] != 0 and capacity_matrix[k, j] != 0:
                                f[i, j, k] = 1  # Found a valid intermediate node path
                                break
                        else:
                            print(f"Cannot find valid path for node pair ({i}, {j})")
        else:
            # When candidate_path exists, use candidate_path to initialize f
            for (i, j), paths in self.candidate_path.items():
                if i == j:
                    continue

                direct_path_found = False
                for path in paths:
                    if len(path) == 2 and path[0] == i and path[1] == j:
                        f[i, j, j] = 1  # Direct path
                        direct_path_found = True
                        break

                if not direct_path_found:
                    for path in paths:
                        for k in path[1:-1]:
                            if capacity_matrix[i, k] != 0 and capacity_matrix[k, j] != 0:
                                f[i, j, k] = 1  # Found a valid intermediate node path
                                break
                        else:
                            continue
                        break
                    else:
                        print(f"Cannot find valid path for node pair ({i}, {j})")
        return f

    def get_start_end_array(self, max_indices):
        N = self.topology.number_of_nodes()
        starts = max_indices[:, 0]
        ends = max_indices[:, 1]
        start_counts = Counter(starts)
        end_counts = Counter(ends)
        total_counts = start_counts + end_counts

        sorted_points = sorted(range(N), key=lambda x: total_counts.get(x, 0), reverse=True)

        pairs = []
        points_info = []
        for point, count in start_counts.items():
            points_info.append((count, point, True))  # True indicates a start node
        for point, count in end_counts.items():
            if point not in start_counts:  # Only add endpoints not already present as start nodes
                points_info.append((count, point, False))  # False indicates an end node

        points_info.sort(key=lambda x: (-x[0], x[2]))

        for _, point, is_start in points_info:
            for other_point in sorted_points:
                if other_point != point: 
                    if is_start:
                        pairs.append((int(point), int(other_point)))  
                    else:
                        pairs.append((int(other_point), int(point)))  

        return pairs

    def update_f(self, utilization, u_max_prime, i, j, demand):
        if demand[i, j] == 0:
            f_ij = np.zeros(self.topology.number_of_nodes())
            return f_ij
        N = self.topology.number_of_nodes()
        f_ij_f = (u_max_prime - utilization[i, :]) * self.topology.capacity_matrix[i, :] / \
                 demand[i, j]
        f_ij_b = (u_max_prime - utilization[:, j]) * self.topology.capacity_matrix[:, j] / \
                 demand[i, j]


        f_ij_f[i] = 0
        f_ij_f[j] = float("inf")


        f_ij = np.minimum(f_ij_f, f_ij_b)
        f_ij = np.maximum(f_ij, 0)


        f_ij[j] = np.maximum((u_max_prime - utilization[i, j]),0) * self.topology.capacity_matrix[i, j] / \
                  demand[i, j]

        f_ij *= self.mask_matrix[i, j, :]

        return f_ij


    def update_f_path(self, utilization, u_max_prime, i, j, demand):


        N = self.topology.number_of_nodes()

        paths = self.candidate_path[(i, j)]
        num_paths = len(paths)  #
        f_ij = np.zeros(num_paths)

        for k, path in enumerate(paths):
            for k, path in enumerate(paths):
                node_pairs = [(path[l], path[l + 1]) for l in range(len(path) - 1)]

                link_utilizations = np.array([utilization[node1, node2] for node1, node2 in node_pairs])
                link_capacities = np.array([self.topology.capacity_matrix[node1, node2] for node1, node2 in node_pairs])

                link_utilizations = u_max_prime - link_utilizations
                path_utilization = link_utilizations * link_capacities / demand[i, j]
                path_utilization = np.where(demand[i, j] != 0,
                                            link_utilizations * link_capacities / demand[i, j],
                                            0)
                path_utilization = np.maximum(path_utilization, 0)
                f_ij[k] = np.min(path_utilization)

            return f_ij

    def calculate_bandwidth_utilization(self, f, traffic_matrix, bandwidth_matrix):
        N = self.topology.number_of_nodes()
        numerator = np.zeros((N, N))
        for k in range(N):
            middd = f[:, :, k] * traffic_matrix
            numerator[:, k] += np.sum(middd, axis=1)
            numerator[k, :] += np.sum(middd, axis=0)
        # Compute the denominator
        denominator = bandwidth_matrix

        # Avoid division by zero by using np.where
        with np.errstate(divide='ignore', invalid='ignore'):
            utilization = np.where(denominator != 0, numerator / denominator, 0)

        # Handle cases where both numerator and denominator are zero
        utilization = np.where((denominator == 0) & (numerator == 0), 0, utilization)

        return utilization

    def binary_search_optimal_u(self, utilization, update_f, i, j, demand, upper_bound=None, lower_bound=None,
                                target_sum=1,
                                tol=1e-10):
        if upper_bound is None:
            upper_bound = np.max(utilization)
            lower_bound = np.min(utilization)

        while upper_bound - lower_bound > tol:
            mid_u = (lower_bound + upper_bound) / 2
            if demand[i, j] == 0:
                lower_bound = upper_bound = 0
                break
            else:
                result = np.sum(update_f(utilization, mid_u, i, j, demand))
            # result = np.sum(update_f(utilization, mid_u, i, j, demand))

            if result > target_sum:
                upper_bound = mid_u
            else:
                lower_bound = mid_u

        return (lower_bound + upper_bound) / 2

    def get_communication_pairs_for_high_bandwidth_edges(self, high_bandwidth_edges):

        # Retrieve the PathtoEdge and SDtoPath matrices
        PathtoEdge = self.PathtoEdge  # |Φ| x |E|
        SDtoPath = self.SDtoPath  # |Ω| x |Φ|

        # Identify which columns (edges) are present in high_bandwidth_edges
        edge_indices = [self.edge_list[tuple(edge)] for edge in high_bandwidth_edges if tuple(edge) in self.edge_list]

        # Select paths corresponding to the high-bandwidth edges
        # A value of 1 in edge_indices indicates the path traverses the high-bandwidth edge
        # PathtoEdge.toarray()
        # PathtoEdge_csc = PathtoEdge.tocsc()
        PathtoEdge_csc = PathtoEdge

        # Assume edge_indices is a list of high-bandwidth edge indices
        # Example: edge_indices = [12862, 7760, 18563, ...]

        # Slice the columns and check whether paths traverse these edges
        # high_bandwidth_paths = np.any(PathtoEdge_csc[:, edge_indices].toarray(), axis=1)
        high_bandwidth_paths=[self.EdgeToPath_dict[edge] for edge in edge_indices]
        high_bandwidth_paths = []
        for edge in edge_indices:
            high_bandwidth_paths.extend(self.EdgeToPath_dict[edge] )
        high_bandwidth_pairs = [self.PathtoSD_dict[p] for p in high_bandwidth_paths]
        # high_bandwidth_paths = np.any(self.PathtoEdge_T_sparse[edge_indices,:],axis=0)
        # high_bandwidth_paths = np.where(PathtoEdge_csc[:, edge_indices])[0]
        # # high_bandwidth_paths = np.any(PathtoEdge[:, edge_indices], axis=1)  # Select paths that traverse the high-bandwidth edges

        # # Select the communication pairs corresponding to high-bandwidth paths
        # # Filter communication pairs using these high-bandwidth paths via the SDtoPath matrix
        # # high_bandwidth_pairs = np.any(SDtoPath[:, high_bandwidth_paths], axis=1)
        # # SDtoPath_csc = SDtoPath.tocsc()
        # SDtoPath_csc = SDtoPath

        # # Assume high_bandwidth_paths is a boolean array indicating high-bandwidth edges
        # # Alternatively, treat it as a list of high-bandwidth path indices
        # # Example: high_bandwidth_paths = [0, 1, 5, ...]

        # # Slice those columns and check whether paths traverse the high-bandwidth paths
        # # high_bandwidth_pairs = np.any(SDtoPath_csc[:, high_bandwidth_paths].toarray(), axis=1)
        # high_bandwidth_pairs = np.where(SDtoPath_csc[:, high_bandwidth_paths].toarray())[0]

        pairs = [self.row_to_SD_pair[i] for i in high_bandwidth_pairs]
        # pairs = [(src, dst) for (src, dst), is_high_bandwidth in zip(self.SD_pair_to_row, high_bandwidth_pairs) if
        #          is_high_bandwidth]
        # pairs = [tuple(edge) for edge in high_bandwidth_edges] + pairs
        
        # # Count how frequently each node appears among high-bandwidth edges
        # node_counts = Counter()
        # for edge in high_bandwidth_edges:
        #     node_counts[edge[0]] += 1  # Start node
        #     node_counts[edge[1]] += 1  # End node

        # # Create a sorted node list prioritizing higher frequencies
        # sorted_nodes = sorted(node_counts.items(), key=lambda x: x[1], reverse=True)
        # sorted_nodes = [node[0] for node in sorted_nodes]

        # # Sort communication pairs according to the high-frequency nodes
        # sorted_pairs = []
        # for node in sorted_nodes:
        #     for pair in pairs:
        #         if node in pair:  # If the communication pair contains the node
        #             sorted_pairs.append(pair)

        return pairs

    def initialize_flow_split_matrix_with_numpy(self):
        """
        Initialize the flow-split matrix using NumPy.
        If a direct path exists, set its ratio to 1 and the others to 0;
        if no direct path exists, evenly split the ratios among the paths.

        Args:
            topology: Topology object containing the number of nodes and the capacity matrix.
            candidate_path (defaultdict): Candidate path sets for all node pairs.

        Returns:
            f: 3D flow-split matrix of shape ``(N, N, max_num_paths)``, where ``max_num_paths`` is the maximum number of paths from i to j.
            flow_ratio_matrix: List of variable names in the flow-split matrix, such as ``w_i_j_k``.
        """
        topology = self.topology
        candidate_path = self.candidate_path
        N = topology.number_of_nodes()

        # Obtain the maximum path count among node pairs to initialize the third dimension of ``f``
        max_num_paths = max(len(paths) for paths in candidate_path.values())

        # Use NumPy to initialize the flow-split matrix with shape ``(N, N, max_num_paths)``
        f = np.zeros((N, N, max_num_paths), dtype=float)

        # Iterate through each communication pair ``(i, j)`` and its candidate paths
        for (i, j), paths in candidate_path.items():
            if i == j:
                continue

            num_paths = len(paths)  # Number of paths from i to j
            if num_paths == 0:
                print(f"No candidate paths for node pair ({i}, {j})")
                continue

            # Check whether a direct path exists
            direct_path_found = False
            for k, path in enumerate(paths):
                if len(path) == 2 and path[0] == i and path[1] == j:
                    # If a direct path exists, set its ratio to 1 and others to 0
                    f[i, j, :] = 0  # Reset all path ratios to 0
                    f[i, j, k] = 1  # Set the direct path ratio to 1
                    direct_path_found = True
                    break  # Stop once the direct path is found

            if not direct_path_found:
                # If no direct path exists, distribute ratios evenly
                f[i, j, :num_paths] = 1 / num_paths  # Evenly split the path ratios
        return f

    def initialize_flow_split_matrix_randomly(self):
        """
        Randomly initialize the flow-split matrix.
        For each communication pair ``(i, j)``, randomly generate split ratios for candidate paths so that they sum to 1.

        Returns:
            f: 3D flow-split matrix of shape ``(N, N, max_num_paths)``, where ``max_num_paths`` is the maximum number of paths from i to j.
        """
        topology = self.topology
        candidate_path = self.candidate_path
        N = topology.number_of_nodes()

        # Obtain the maximum path count among node pairs to initialize the third dimension of ``f``
        max_num_paths = max(len(paths) for paths in candidate_path.values())

        # Use NumPy to initialize the flow-split matrix with shape ``(N, N, max_num_paths)``
        f = np.zeros((N, N, max_num_paths), dtype=float)

        # Iterate through each communication pair ``(i, j)`` and its candidate paths
        for (i, j), paths in candidate_path.items():
            if i == j:
                continue

            num_paths = len(paths)  # Number of paths from i to j
            if num_paths == 0:
                print(f"No candidate paths for node pair ({i}, {j})")
                continue

            # Generate ``num_paths`` random values and normalize them
            random_weights = np.random.rand(num_paths)
            random_weights /= random_weights.sum()  # Ensure the ratios sum to 1

            # Assign the generated random ratios to the flow-split matrix
            f[i, j, :num_paths] = random_weights

        return f

   
    import numpy as np

    def construct_SDtoPath_and_PathtoEdge(self):
        N = self.topology.number_of_nodes()
        all_paths = []
        all_edges = []
        SD_pair_to_row = {}
        self.row_to_SD_pair = {}
        edge_list = {}

        # 1. Collect all paths and edges
        row_index = 0
        for i in range(N):
            for j in range(N):
                # Add only edges that exist in the topology
                if i !=j:
                    SD_pair_to_row[(i, j)] = row_index
                    self.row_to_SD_pair[row_index] = (i, j)  # Build the reverse mapping
                    row_index += 1
                    paths = self.candidate_path[(i, j)]

                    all_paths.extend(paths)

                if self.topology.has_edge(i, j):
                    all_edges.append((i, j))  # Append edges from the topology

        edge_list = {edge: idx for idx, edge in enumerate(all_edges)}
        path_to_index = {tuple(path): idx for idx, path in enumerate(all_paths)}

        # 2. Build the SDtoPath matrix (|Ω| x |Φ|)
        num_paths = len(all_paths)
        num_SD_pairs = len(SD_pair_to_row)
        
        # Create a zero-filled 2D matrix
        from scipy.sparse import lil_matrix
        self.SDtoPath = lil_matrix((num_SD_pairs, num_paths), dtype=np.int0)
        
        SDtoPath_dict = {}

    # Batch-build the non-zero elements
        self.PathtoSD_dict = {}
        for (i, j), row_idx in SD_pair_to_row.items():
            paths = self.candidate_path[(i, j)]  # Retrieve candidate paths
            SDtoPath_dict[row_idx] = []  # Initialize the dictionary entry
            
            for path in paths:
                path_idx = path_to_index[tuple(path)]  # Find the column index corresponding to the path
                self.SDtoPath[row_idx, path_idx] = 1  # Set the value in the sparse matrix
                SDtoPath_dict[row_idx].append(path_idx)  # Update the dictionary
                self.PathtoSD_dict[path_idx]=row_idx

    

        # 3. Build the PathtoEdge matrix (|Φ| x |E|)
        num_edges = len(edge_list)

        # Create a zero-filled 2D matrix
        self.EdgeToPath_dict = defaultdict(list)  
        self.PathtoEdge_T_sparse = lil_matrix(( num_edges,num_paths), dtype=np.float32)
        PathtoEdge = np.zeros((num_paths, num_edges), dtype=int)
        PathtoEdge_dict={}
        for path_idx, path in enumerate(all_paths):
            PathtoEdge_dict[path_idx]=[]
            for l in range(len(path) - 1):
                edge = (path[l], path[l + 1])
                edge_idx = edge_list[edge]
                PathtoEdge[path_idx, edge_idx] = 1
                self.PathtoEdge_T_sparse[edge_idx,path_idx ] = 1
                PathtoEdge_dict[path_idx].append(edge_idx)
                self.EdgeToPath_dict[edge_idx].append(path_idx)
                

        return  PathtoEdge, SD_pair_to_row, edge_list,SDtoPath_dict,PathtoEdge_dict

    def calculate_bandwidth_utilization_path(self, traffic_matrix):
        """
        Compute bandwidth utilization based on the new matrix structure and flow-split matrix ``f``.

        Args:
            traffic_matrix: Traffic demand matrix representing demand between each communication pair.

        Returns:
            utilization: Bandwidth utilization matrix representing utilization of each link.
        """
        # Construct the SDtoPath and PathtoEdge matrices

        # Select off-diagonal ``(i, j, :)`` elements using the 3D mask
        R = self.f[self.mask_3d]  # Flatten the flow-split matrix ``f``
        DM = traffic_matrix[self.mask].flatten()  # Extract and flatten the off-diagonal elements according to the mask

        # Preprocess the capacity matrix ``C`` to avoid dividing by zero
        C = self.C
        C = np.where(C == 0, 1e-9, C)  # Replace zeros with a very small value

        # Compute per-path traffic: FlowOnPath = SDtoPath^T × DM ⊙ R


        
        FlowOnPath = np.zeros(len(R))
        # Perform matrix multiplication
        for i in range(len(DM)):
            
            FlowOnPath[self.SDtoPath_dict[i]] = DM[i]

        # FlowOnPath = self.SDtoPath_sparse.T.dot(DM)

        # Multiply by the ``R`` matrix
        FlowOnPath = FlowOnPath * R
        
        
        # FlowOnPath = (SDtoPath.T @ DM) * R

        # Convert PathtoEdge to a dense matrix if it is sparse
        # if isinstance(PathtoEdge, sparse.spmatrix):
        #     PathtoEdge = PathtoEdge.toarray()

        # FlowOnEdge = np.zeros(len(C))
        # # Compute link traffic
        # for i in range(len(FlowOnPath)):
        #     FlowOnEdge[self.PathtoEdge_dict[i]]+=FlowOnPath[i]
        # FlowOnEdge = PathtoEdge.T @ FlowOnPath
        FlowOnEdge = self.PathtoEdge_T_sparse @ FlowOnPath
        # Compute bandwidth utilization for each link
        utilization = FlowOnEdge / C

        # Restore the matrix to its original shape
        utilization_full = np.zeros(traffic_matrix.shape)
        utilization_full[self.uti_restore] = utilization

        return utilization_full,utilization

    def calculate_flatten_mask(self):
        f_shape = self.f.shape
        N = f_shape[0]  # Assume f is an N x N x K 3D array
        K = f_shape[2]  # Third dimension representing the number of paths

        # Generate a 2D mask excluding diagonal elements ``(i, i)``
        mask_2d = ~np.eye(N, dtype=bool)

        # Create a 3D mask initialized to all False
        mask_3d = np.zeros_like(self.f, dtype=bool)

        for i in range(N):
            for j in range(N):
                if mask_2d[i, j]:  # Only process off-diagonal elements
                    # Obtain the number of paths for ``(i, j)`` via ``self.candidate_path[(i, j)]``
                    if (i, j) in self.candidate_path:
                        path_count = len(self.candidate_path[(i, j)])  # Number of paths
                        if path_count > 0:
                            # Mark the first ``path_count`` paths as True in the 3D mask
                            mask_3d[i, j, :path_count] = True

        # Store the mask on ``self``
        self.mask_3d = mask_3d
        # Create a boolean mask that removes the diagonal
        self.mask = ~np.eye(N, dtype=bool)

    def flatten_f(self, f):
        f_shape = f.shape
        N = f_shape[0]  # Assume f is an N x N x K 3D array

        mask_2d = ~np.eye(N, dtype=bool)  # Generate a 2D mask excluding diagonal elements ``(i, i)``

        # Expand to a 3D mask, filtering elements whose third dimension aligns with the first two
        mask_3d = np.repeat(mask_2d[:, :, np.newaxis], f.shape[2], axis=2)

        # Select off-diagonal ``(i, j, :)`` elements using the 3D mask
        f_filtered = f[mask_3d]
        # Flatten the off-diagonal portion
        flattened_f = f_filtered.flatten()
        return flattened_f
