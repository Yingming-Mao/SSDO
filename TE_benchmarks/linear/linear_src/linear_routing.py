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
                    # 你也可以根据需要采取一些其他措施，比如跳过这一步、使用默认值、或终止程序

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
            points_info.append((count, point, True))  # True 表示是起点
        for point, count in end_counts.items():
            if point not in start_counts:  # 只添加终点未在起点出现的点
                points_info.append((count, point, False))  # False 表示是终点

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

        # 获取 PathtoEdge 矩阵和 SDtoPath 矩阵
        PathtoEdge = self.PathtoEdge  # |Φ| x |E|
        SDtoPath = self.SDtoPath  # |Ω| x |Φ|

        # 找出哪些列(边)在 high_bandwidth_edges 中
        edge_indices = [self.edge_list[tuple(edge)] for edge in high_bandwidth_edges if tuple(edge) in self.edge_list]

        # 根据高带宽的边选择相应的路径
        # 对应列 edge_indices 中的 1 表示某条路径经过了该高带宽边
        # PathtoEdge.toarray()
        # PathtoEdge_csc = PathtoEdge.tocsc()
        PathtoEdge_csc = PathtoEdge

        # 假设 edge_indices 是一个包含高带宽边索引的列表
        # 例如：edge_indices = [12862, 7760, 18563, ...]

        # 切片列并检查路径是否经过这些边
        # high_bandwidth_paths = np.any(PathtoEdge_csc[:, edge_indices].toarray(), axis=1)
        high_bandwidth_paths=[self.EdgeToPath_dict[edge] for edge in edge_indices]
        high_bandwidth_paths = []
        for edge in edge_indices:
            high_bandwidth_paths.extend(self.EdgeToPath_dict[edge] )
        high_bandwidth_pairs = [self.PathtoSD_dict[p] for p in high_bandwidth_paths]
        # high_bandwidth_paths = np.any(self.PathtoEdge_T_sparse[edge_indices,:],axis=0)
        # high_bandwidth_paths = np.where(PathtoEdge_csc[:, edge_indices])[0]
        # # high_bandwidth_paths = np.any(PathtoEdge[:, edge_indices], axis=1)  # 选择经过高带宽边的路径

        # # 根据高带宽路径，选择对应的通信对
        # # 通过 SDtoPath 矩阵筛选出使用这些高带宽路径的通信对
        # # high_bandwidth_pairs = np.any(SDtoPath[:, high_bandwidth_paths], axis=1)
        # # SDtoPath_csc = SDtoPath.tocsc()
        # SDtoPath_csc = SDtoPath

        # # 假设 high_bandwidth_paths 是一个布尔数组，指示哪些边为高带宽边
        # # 或者是一个高带宽路径索引的列表
        # # 例如：high_bandwidth_paths = [0, 1, 5, ...]

        # # 对这些列切片并检查路径是否经过这些高带宽路径
        # # high_bandwidth_pairs = np.any(SDtoPath_csc[:, high_bandwidth_paths].toarray(), axis=1)
        # high_bandwidth_pairs = np.where(SDtoPath_csc[:, high_bandwidth_paths].toarray())[0]

        pairs = [self.row_to_SD_pair[i] for i in high_bandwidth_pairs]
        # pairs = [(src, dst) for (src, dst), is_high_bandwidth in zip(self.SD_pair_to_row, high_bandwidth_pairs) if
        #          is_high_bandwidth]
        # pairs = [tuple(edge) for edge in high_bandwidth_edges] + pairs
        
        # # 统计高带宽边中每个节点出现的频率
        # node_counts = Counter()
        # for edge in high_bandwidth_edges:
        #     node_counts[edge[0]] += 1  # 起点
        #     node_counts[edge[1]] += 1  # 终点

        # # 创建一个排序的节点列表，优先节点出现次数高的
        # sorted_nodes = sorted(node_counts.items(), key=lambda x: x[1], reverse=True)
        # sorted_nodes = [node[0] for node in sorted_nodes]

        # # 按照高频节点的顺序对通信对进行排序
        # sorted_pairs = []
        # for node in sorted_nodes:
        #     for pair in pairs:
        #         if node in pair:  # 如果通信对包含该节点
        #             sorted_pairs.append(pair)

        return pairs

    def initialize_flow_split_matrix_with_numpy(self):
        """
        使用 numpy 初始化分流比矩阵。
        如果有直连路径，设置直连路径的比例为1，其他为0；
        如果没有直连路径，则均分路径的比例。

        Args:
            topology: 包含节点数量和容量矩阵的拓扑结构对象。
            candidate_path (defaultdict): 包含所有节点对的候选路径集合。

        Returns:
            f: 三维分流比矩阵，形状为 (N, N, max_num_paths)，其中 max_num_paths 是从 i 到 j 的最大路径数。
            flow_ratio_matrix: 包含分流比矩阵的变量名列表，如 w_i_j_k。
        """
        topology = self.topology
        candidate_path = self.candidate_path
        N = topology.number_of_nodes()

        # 获取所有节点对中的最大路径数，来初始化f矩阵的第三维度
        max_num_paths = max(len(paths) for paths in candidate_path.values())

        # 使用 numpy 初始化分流比矩阵，形状为 (N, N, max_num_paths)
        f = np.zeros((N, N, max_num_paths), dtype=float)

        # 遍历每个通信对 (i, j) 和其对应的候选路径
        for (i, j), paths in candidate_path.items():
            if i == j:
                continue

            num_paths = len(paths)  # 从 i 到 j 的路径数量
            if num_paths == 0:
                print(f"节点对 ({i}, {j}) 没有候选路径")
                continue

            # 检查是否有直连路径
            direct_path_found = False
            for k, path in enumerate(paths):
                if len(path) == 2 and path[0] == i and path[1] == j:
                    # 如果有直连路径，将其分流比设为1，其他路径设为0
                    f[i, j, :] = 0  # 重置所有路径的比例为0
                    f[i, j, k] = 1  # 直连路径的分流比为1
                    direct_path_found = True
                    break  # 找到直连路径后停止检查

            if not direct_path_found:
                # 如果没有直连路径，均分每条路径的比例
                f[i, j, :num_paths] = 1 / num_paths  # 均分路径比例
        return f

    def initialize_flow_split_matrix_randomly(self):
        """
        随机初始化分流比矩阵。
        对于每个通信对 (i, j)，为其候选路径随机生成分流比，确保每个路径的分流比和为1。

        Returns:
            f: 三维分流比矩阵，形状为 (N, N, max_num_paths)，其中 max_num_paths 是从 i 到 j 的最大路径数。
        """
        topology = self.topology
        candidate_path = self.candidate_path
        N = topology.number_of_nodes()

        # 获取所有节点对中的最大路径数，来初始化f矩阵的第三维度
        max_num_paths = max(len(paths) for paths in candidate_path.values())

        # 使用 numpy 初始化分流比矩阵，形状为 (N, N, max_num_paths)
        f = np.zeros((N, N, max_num_paths), dtype=float)

        # 遍历每个通信对 (i, j) 和其对应的候选路径
        for (i, j), paths in candidate_path.items():
            if i == j:
                continue

            num_paths = len(paths)  # 从 i 到 j 的路径数量
            if num_paths == 0:
                print(f"节点对 ({i}, {j}) 没有候选路径")
                continue

            # 生成 num_paths 个随机数，并将其归一化
            random_weights = np.random.rand(num_paths)
            random_weights /= random_weights.sum()  # 确保所有分流比之和为 1

            # 将生成的随机分流比赋值给分流比矩阵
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
                # 仅添加 topology 中已有的边
                if i !=j:
                    SD_pair_to_row[(i, j)] = row_index
                    self.row_to_SD_pair[row_index] = (i, j)  # 构建反向映射
                    row_index += 1
                    paths = self.candidate_path[(i, j)]

                    all_paths.extend(paths)

                if self.topology.has_edge(i, j):
                    all_edges.append((i, j))  # 添加 topology 中的边

        edge_list = {edge: idx for idx, edge in enumerate(all_edges)}
        path_to_index = {tuple(path): idx for idx, path in enumerate(all_paths)}

        # 2. Build the SDtoPath matrix (|Ω| x |Φ|)
        num_paths = len(all_paths)
        num_SD_pairs = len(SD_pair_to_row)
        
        # 创建一个全为0的二维矩阵
        from scipy.sparse import lil_matrix
        self.SDtoPath = lil_matrix((num_SD_pairs, num_paths), dtype=np.int0)
        
        SDtoPath_dict = {}

    # 批量构建非零元素
        self.PathtoSD_dict = {}
        for (i, j), row_idx in SD_pair_to_row.items():
            paths = self.candidate_path[(i, j)]  # 获取候选路径
            SDtoPath_dict[row_idx] = []  # 初始化字典条目
            
            for path in paths:
                path_idx = path_to_index[tuple(path)]  # 找到路径对应的列索引
                self.SDtoPath[row_idx, path_idx] = 1  # 在稀疏矩阵中设置值
                SDtoPath_dict[row_idx].append(path_idx)  # 更新字典
                self.PathtoSD_dict[path_idx]=row_idx

    

        # 3. Build the PathtoEdge matrix (|Φ| x |E|)
        num_edges = len(edge_list)

        # 创建一个全为0的二维矩阵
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
        基于新的矩阵结构和路径分流比 f 计算带宽利用率。

        Args:
            traffic_matrix: 流量需求矩阵，表示每对通信对之间的流量需求。

        Returns:
            utilization: 带宽利用率矩阵，表示每条链路的利用率。
        """
        # 构造 SDtoPath 和 PathtoEdge 矩阵

        # 通过三维掩码选择非对角线的 (i, j, :) 元素
        R = self.f[self.mask_3d]  # 将路径分流比矩阵 f 扁平化
        DM = traffic_matrix[self.mask].flatten()  # 根据掩码提取非对角线元素，并展平

        # 提前对链路容量矩阵 C 处理 0 值，避免除以 0
        C = self.C
        C = np.where(C == 0, 1e-9, C)  # 将 0 替换为一个很小的值

        # 计算每条路径上的流量：FlowOnPath = SDtoPath^T × DM ⊙ R


        
        FlowOnPath = np.zeros(len(R))
        # 进行矩阵乘法
        for i in range(len(DM)):
            
            FlowOnPath[self.SDtoPath_dict[i]] = DM[i]

        # FlowOnPath = self.SDtoPath_sparse.T.dot(DM)

        # 与 R 矩阵相乘
        FlowOnPath = FlowOnPath * R
        
        
        # FlowOnPath = (SDtoPath.T @ DM) * R

        # 将 PathtoEdge 转换为稠密矩阵（如果它是稀疏矩阵）
        # if isinstance(PathtoEdge, sparse.spmatrix):
        #     PathtoEdge = PathtoEdge.toarray()

        # FlowOnEdge = np.zeros(len(C))
        # # 计算链路流量
        # for i in range(len(FlowOnPath)):
        #     FlowOnEdge[self.PathtoEdge_dict[i]]+=FlowOnPath[i]
        # FlowOnEdge = PathtoEdge.T @ FlowOnPath
        FlowOnEdge = self.PathtoEdge_T_sparse @ FlowOnPath
        # 计算每条链路的带宽利用率
        utilization = FlowOnEdge / C

        # 恢复原始形状的矩阵
        utilization_full = np.zeros(traffic_matrix.shape)
        utilization_full[self.uti_restore] = utilization

        return utilization_full,utilization

    def calculate_flatten_mask(self):
        f_shape = self.f.shape
        N = f_shape[0]  # 假设 f 是一个 N x N x K 的三维数组
        K = f_shape[2]  # 第三维度，表示路径数

        # 生成二维掩码，去除 (i, i)
        mask_2d = ~np.eye(N, dtype=bool)

        # 创建一个三维掩码，初始化为全 False
        mask_3d = np.zeros_like(self.f, dtype=bool)

        for i in range(N):
            for j in range(N):
                if mask_2d[i, j]:  # 只处理非对角线元素
                    # 获取 (i, j) 对应的路径数，通过 self.candidate_path[(i, j)]
                    if (i, j) in self.candidate_path:
                        path_count = len(self.candidate_path[(i, j)])  # 获取路径数
                        if path_count > 0:
                            # 将三维掩码中的前 path_count 个路径标记为 True
                            mask_3d[i, j, :path_count] = True

        # 将掩码保存到 self
        self.mask_3d = mask_3d
        # 创建一个布尔掩码，去掉对角线
        self.mask = ~np.eye(N, dtype=bool)

    def flatten_f(self, f):
        f_shape = f.shape
        N = f_shape[0]  # 假设 f 是一个 N x N x K 的三维数组

        mask_2d = ~np.eye(N, dtype=bool)  # 生成二维掩码，去除 (i, i)

        # 扩展为三维掩码，第三维度与前两维相同的元素被过滤
        mask_3d = np.repeat(mask_2d[:, :, np.newaxis], f.shape[2], axis=2)

        # 通过三维掩码选择非对角线的 (i, j, :) 元素
        f_filtered = f[mask_3d]
        # 展平非对角线部分
        flattened_f = f_filtered.flatten()
        return flattened_f
