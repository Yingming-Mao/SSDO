import numpy as np
from collections import Counter
from .utils import dict_to_numpy, create_submatrices, split_until_limit
import time

class RouteTool:
    @classmethod
    def get_traffic(cls, N, f, traffic_matrix):
        return np.array([[sum(f[i, j_prime, j] * traffic_matrix[i, j_prime] for j_prime in range(N)) + \
                          sum(f[i_prime, j, i] * traffic_matrix[i_prime, j] for i_prime in range(N)) if i != j else 0
                          for j in range(N)] for i in range(N)])

    @classmethod
    def calculate_bandwidth_utilization(cls, N, f, traffic_matrix, n_matrix, bandwidth_matrix):
        """
        Calculate bandwidth utilization.

        Args:
            N (int): Number of nodes.
            f (np.ndarray): A ``(N, N, N)`` array describing path relationships between nodes.
            traffic_matrix (dict or np.ndarray): A ``(N, N)`` array or dictionary describing the traffic matrix.
            n_matrix (np.ndarray): A ``(N, N)`` array describing connectivity between nodes.
            bandwidth_matrix (dict or np.ndarray): A ``(N, N)`` array or dictionary describing bandwidth between nodes.

        Returns:
            np.ndarray: A ``(N, N)`` array representing bandwidth utilization.

        """
        # Convert n_matrix and bandwidth_matrix to NumPy arrays if they aren't already
        n_matrix = np.asarray(n_matrix)
        bandwidth_matrix = dict_to_numpy(bandwidth_matrix, N)
        traffic_matrix = dict_to_numpy(traffic_matrix, N)
        numerator = np.zeros((N, N))
        for k in range(N):
            middd = f[:, :, k] * traffic_matrix
            numerator[:, k] += np.sum(middd, axis=1)
            numerator[k, :] += np.sum(middd, axis=0)
        # Compute the denominator
        denominator = n_matrix * bandwidth_matrix
        with np.errstate(divide='ignore', invalid='ignore'):
            utilization = np.where(denominator != 0, numerator / denominator, 0)
        # Handle cases where both numerator and denominator are zero
        utilization = np.where((denominator == 0) & (numerator == 0), 0, utilization)
        return utilization

    @classmethod
    def update_n_matrix_based_on_utilization(cls, N, R, R_c, n_matrix, utilization):
        """
        Update ``n_matrix`` based on bandwidth utilization.

        Args:
            N (int): Number of nodes.
            R (list or np.ndarray): Length-``N`` list or array of residual capacity per node.
            R_c (list or np.ndarray): Length-``N`` list or array of total capacity per node.
            n_matrix (np.ndarray): ``(N, N)`` array describing connectivity between nodes.
            utilization (np.ndarray): ``(N, N)`` array of bandwidth utilization.

        Returns:
            None.
        """
        flattened_matrix = utilization.flatten()
        sorted_indices = np.argsort(-flattened_matrix)
        sorted_indices_2d = np.unravel_index(sorted_indices, utilization.shape)
        sorted_index_tuples = list(zip(*sorted_indices_2d))
        for index in sorted_index_tuples:
            R_remain = [i - j for i, j in zip(R, R_c)]
            if index[0] == index[1] or np.sum(np.array(R_remain) > 0) <= 1:
                break
        line_plus = min(R_remain[index[0]], R_remain[index[1]])
        n_matrix[index] += line_plus
        n_matrix[index[1], index[0]] += line_plus
        R_c[index[0]] += line_plus
        R_c[index[1]] += line_plus

    @classmethod
    def initialize_f(cls, N, n_matrix):
        """
        Initialize and return a three-dimensional array ``f`` describing paths between nodes.

        Returns:
            np.ndarray: A ``(N, N, N)`` array representing the path relationships between nodes.

        Raises:
            None.

        """
        f = np.zeros((N, N, N), dtype=float)
        for i in range(N):
            for j in range(N):
                if i == j:
                    pass
                elif n_matrix[i, j] != 0:
                    for k in range(N):
                        if k == j:
                            f[i, j, k] = 1  # Direct path
                else:
                    found = False
                    for k in range(N):
                        if n_matrix[i, k] != 0 and n_matrix[k, j] != 0 and found == False:
                            f[i, j, k] = 1  # Found a valid intermediate node
                            found = True
        return f

    @classmethod
    def binary_search_optimal_u(cls, utilization, update_f, i, j, traffic, mask_matrix, upper_bound=None,
                                lower_bound=None, target_sum=1,
                                tol=1e-10):
        """
        Use binary search to find the optimal ``u`` such that ``np.sum(update_f(utilization, u))`` equals ``target_sum``.

        Args:
            utilization (numpy.ndarray): Utilization array.
            update_f (Callable): Function that accepts ``(utilization, u)`` and returns an array of the same shape.
            target_sum (float): Target sum, defaults to ``1``.
            tol (float): Tolerance used to stop the search, defaults to ``1e-6``.

        Returns:
            float: The optimal value of ``u``.
        """
        if upper_bound is None:
            upper_bound = np.max(utilization)
            lower_bound = np.min(utilization)

        while upper_bound - lower_bound > tol:
            mid_u = (lower_bound + upper_bound) / 2
            if np.min(update_f(utilization, mid_u, i, j, traffic, mask_matrix))<0:
                import pdb;pdb.set_trace()
                
            result = np.sum(update_f(utilization, mid_u, i, j, traffic, mask_matrix))

            if result > target_sum:
                upper_bound = mid_u
            else:
                lower_bound = mid_u

        return (lower_bound + upper_bound) / 2

    @classmethod
    def lp_rapid(cls, n_matrix, bandwidth_matrix, traffic_matrix, N, epoch, f, mask_matrix,time_limit, tol=1e-5):
        """
        Quickly solve the routing matrix ``f`` via linear iteration and return ``f`` and the maximum utilization.

        Args:
            n_matrix (np.ndarray): ``(N, N)`` array describing connectivity between nodes.
            bandwidth_matrix (dict or np.ndarray): ``(N, N)`` array or dictionary describing link bandwidth.
            traffic_matrix (dict or np.ndarray): ``(N, N)`` array or dictionary describing traffic between nodes.
            N (int): Total number of nodes.
            epoch (int): Number of iterations.
            tol (float, optional): Convergence threshold, default ``1e-5``.

        Returns:
            Tuple[np.ndarray, float]: The routing matrix ``f`` and the maximum bandwidth utilization.

        Raises:
            ValueError: Raised inside ``update_f`` when ``traffic_matrix[i, j]`` is ``0`` to avoid division by zero.

        """

        def update_f(utilization, u_max_prime, i, j, demand, mask_matrix):
            if demand[i, j] == 0:
                f_ij = np.zeros(utilization.shape[0])
                return f_ij
            # Compute f_ij_f and f_ij_b
            f_ij_f = (u_max_prime - utilization[i, :]) * bandwidth_matrix[i, :] / \
                     demand[i, j]
            f_ij_b = (u_max_prime - utilization[:, j]) * bandwidth_matrix[:, j] / \
                     demand[i, j]

            # Ensure f_ij_f[i] is 0 and f_ij_f[j] is positive infinity
            f_ij_f[i] = 0
            f_ij_f[j] = float("inf")

            # Compute the initial f_ij
            f_ij = np.minimum(f_ij_f, f_ij_b)
            f_ij = np.maximum(f_ij, 0)

            # Update f_ij[j]
            f_ij[j] = np.maximum((u_max_prime - utilization[i, j]), 0) * bandwidth_matrix[i, j] / \
                      demand[i, j]
            if np.min(f_ij) < 0:
                # print(1)  # Debug output disabled
                pass
            # Apply the mask matrix computed during initialization
            f_ij *= mask_matrix[i, j, :]

            return f_ij


        def get_start_end_array(max_indices, N):
            """
            Build the communication pairs that require optimization from the maximum indices.

            Args:
                max_indices (np.ndarray): ``(M, 2)`` array of start and end indices.
                N (int): Total number of nodes.

            Returns:
                list: Communication pairs to optimize, each as ``(start, end)``.

            """
            # Build all communication pairs that require optimization (pairs can repeat)
            all_points = set(range(N))
            starts = max_indices[:, 0]
            ends = max_indices[:, 1]
            start_counts = Counter(starts)
            end_counts = Counter(ends)
            total_counts = start_counts + end_counts
            # Combine start and end information and mark start nodes
            points_info = []
            for point, count in start_counts.items():
                points_info.append((count, point, True))  # True indicates a start node
            for point, count in end_counts.items():
                if point not in [p for _, p, _ in points_info]:  # Avoid adding duplicates
                    points_info.append((count, point, False))  # False indicates an end node
            # Sort by frequency (descending), breaking ties using the start flag
            points_info.sort(key=lambda x: (-x[0], x[2]), reverse=True)
            # Create a dictionary of all nodes and their total counts (defaulting to 0)
            sorted_points_dict = {point: total_counts.get(point, 0) for point in all_points}
            # Convert the dictionary to a list sorted by total counts in descending order
            sorted_points = sorted(sorted_points_dict.items(), key=lambda x: x[1], reverse=True)
            # sorted_points = sorted_points_dict.items()
            sorted_points = [i[0] for i in sorted_points]
            pairs = []
            # Iterate through each point entry
            for info in points_info:
                _, point, is_start = info  # Unpack the node and whether it is a start node
                # Generate pairs with all other nodes (excluding itself)
                for other_point in sorted_points:
                    if other_point != point:  # Ensure it is not paired with itself
                        if is_start:
                            pairs.append((int(point), int(other_point)))  # Start node first
                        else:
                            pairs.append((int(other_point), int(point)))  # End node second (if needed)
            return pairs
        start_time=time.time()
        mask = (bandwidth_matrix == 0)
        bandwidth_matrix = dict_to_numpy(bandwidth_matrix, N)
        traffic_matrix = dict_to_numpy(traffic_matrix, N)
        utilization = cls.calculate_bandwidth_utilization(N, f, traffic_matrix, n_matrix, bandwidth_matrix)
        utilization[mask] = 0
        opt = np.max(utilization)
        for _ in range(epoch):
            rounded_utilization = np.round(utilization, 6)
            max_value = np.max(rounded_utilization)
            pairs = get_start_end_array(np.argwhere(np.round(utilization, 6) == max_value),utilization.shape[0])
            # pairs = get_start_end_array(max_indices, N)
            for i, j in pairs:
                if traffic_matrix[i, j] == 0:
                    continue
                no_i = (np.arange(N) != i) & ~mask[i, :]
                no_j = (np.arange(N) != j) & ~mask[:, j]

                if np.min(bandwidth_matrix[no_j, j]) == 0 or np.min(bandwidth_matrix[no_i, i]) == 0:
                    # print(1)  # Debug output disabled
                    pass

                utilization[i, no_i] = utilization[i, no_i] - traffic_matrix[i, j] * f[i, j, no_i] / (
                        n_matrix[i, no_i] * bandwidth_matrix[i, no_i])
                utilization[no_j, j] = utilization[no_j, j] - traffic_matrix[i, j] * f[i, j, no_j] / (
                        n_matrix[no_j, j] * bandwidth_matrix[no_j, j])
                # utilization[mask] = 0
                u_max_prime = max(np.max(utilization[i, no_i]), np.max(utilization[no_j, j]))
                f_ij = update_f(utilization, u_max_prime, i, j, traffic_matrix, mask_matrix)
                if f_ij.sum() >= 1:
                    optimal_u = cls.binary_search_optimal_u(utilization, update_f, i, j, traffic_matrix, mask_matrix,
                                                            tol=tol)
                else:
                    optimal_u = cls.binary_search_optimal_u(utilization, update_f, i, j, traffic_matrix, mask_matrix,
                                                            upper_bound=opt,
                                                            lower_bound=u_max_prime, target_sum=1, tol=tol)
                f_ij = update_f(utilization, optimal_u, i, j, traffic_matrix, mask_matrix)
                f_ij = f_ij / f_ij.sum()
                f[i, j, :] = f_ij
                utilization[i, no_i] = utilization[i, no_i] + traffic_matrix[i, j] * f[i, j, no_i] / (
                        n_matrix[i, no_i] * bandwidth_matrix[i, no_i])
                utilization[no_j, j] = utilization[no_j, j] + traffic_matrix[i, j] * f[i, j, no_j] / (
                        n_matrix[no_j, j] * bandwidth_matrix[no_j, j])


            if opt - np.max(utilization) <= tol * 1e-1:
                break
            if time.time()-start_time >= time_limit:
                break
            opt = np.max(utilization)
        return max_value, f




    def lp_by_gp(cls, n_matrix, s_matrix, d_wave, N, mask_matrix):
        from gurobipy import Model, GRB, quicksum
        f_d = {}
        # Initialize the model
        m = Model("NetworkOptimization")
        # Variables
        f = m.addVars(N, N, N, name="f", lb=0)  # Flow allocation variables
        u = m.addVar(name="u")  # Objective variable

        # Objective function
        m.setObjective(u, GRB.MINIMIZE)

        # Constraints (omitting portions identical to the original code)
        # Constraints

        for i in range(N):
            for j in range(N):
                for k in range(N):
                    if i == j or i == k:
                        m.addConstr(f[i, j, k] == 0, name=f"f_zero_{i}_{j}_{k}")
                    if mask_matrix[i,j,k]==0:
                        m.addConstr(f[i, j, k] == 0, name=f"f_zero_{i}_{j}_{k}")
                        

        # Flow conservation constraints
        for i in range(N):
            for j in range(N):
                if i != j:
                    m.addConstr(quicksum(f[i, j, k] for k in range(N)) == 1, name=f"flow_sum_{i}_{j}")

        # Cost constraints (optimized to reduce redundant computation)
        cost_sums = {}
        for i in range(N):
            for j in range(N):
                if i != j:
                    outgoing_cost = quicksum(f[i, jp, j] * d_wave[i, jp] for jp in range(N))
                    incoming_cost = quicksum(f[ip, j, i] * d_wave[ip, j] for ip in range(N))
                    cost_sums[(i, j)] = outgoing_cost + incoming_cost
                    m.addConstr(cost_sums[(i, j)] <= u * n_matrix[i][j] * s_matrix[i, j], name=f"cost_{i}_{j}")

        # Solve the model
        m.setParam('OutputFlag', 0)
        m.setParam('TimeLimit', 43200 )
        m.optimize()

        # Output results
        if m.SolCount > 0:
            for key, var in f.items():
                f_d[key] = var.x
            return u.x, f_d
        else:
            print("No feasible solution found within the time limit.")
            return None, None

    @classmethod
    def lp_by_gp_sub(cls, n_matrix, s_matrix, d_wave, N, mask_matrix):
        from gurobipy import Model, GRB, quicksum
        f_d = {}
        # Initialize the model
        m = Model("NetworkOptimization")
        non_zero_indices = np.argwhere(d_wave != 0)
        # Variables
        name_path_weight = [f'w_{i}_{j}_{k}'
                            for i, j in non_zero_indices
                            for k in range(N)
                            ]
        f = m.addVars(name_path_weight, lb=0, ub=1, vtype=GRB.CONTINUOUS, name='path_weight')
        # f = m.addVars(N, N, N, name="f", lb=0)  # Flow allocation variables
        u = m.addVar(name="u")  # Objective variable

        # Objective function
        m.setObjective(u, GRB.MINIMIZE)

        # Constraints (omitting portions identical to the original code)
        # Constraints

        for i, j in non_zero_indices:
            for k in range(N):
                if i == j or i == k:
                    m.addConstr(f[f'w_{i}_{j}_{k}'] == 0, name=f"f_zero_{i}_{j}_{k}")

        # Flow conservation constraints
        for i, j in non_zero_indices:
            if i != j:
                m.addConstr(quicksum(f[f'w_{i}_{j}_{k}'] for k in range(N)) == 1, name=f"flow_sum_{i}_{j}")

        # Cost constraints (optimized to reduce redundant computation)
        cost_sums = {}
        for i in range(N):
            for j in range(N):
                if i != j:
                    outgoing_cost = quicksum(f[f'w_{i}_{jp}_{j}'] * d_wave[i, jp] for jp in range(N) if
                                             np.any(np.all(non_zero_indices == [i, jp], axis=1)))
                    incoming_cost = quicksum(f[f'w_{ip}_{j}_{i}'] * d_wave[ip, j] for ip in range(N) if
                                             np.any(np.all(non_zero_indices == [ip, j], axis=1)))
                    cost_sums[(i, j)] = outgoing_cost + incoming_cost
                    m.addConstr(cost_sums[(i, j)] <= u * n_matrix[i][j] * s_matrix[i, j], name=f"cost_{i}_{j}")

        # Solve the model
        m.setParam('OutputFlag', 0)
        m.optimize()

        import re
        pattern = r'w_(\d+)_(\d+)_(\d+)'
        # Extract i, j, k
        extracted_values = [re.match(pattern, name).groups() for name in name_path_weight]

        # Convert strings to integers
        extracted_values = [(int(i), int(j), int(k)) for i, j, k in extracted_values]
        f_d = np.zeros((N, N, N))
        # Output results
        if m.status == GRB.OPTIMAL:
            index = 0
            for key, var in f.items():
                f_d[extracted_values[index]] = var.x
                index += 1
            return f_d, u.x
        else:
            print("error")

    @classmethod
    def lp_by_pop(cls, n_matrix, s_matrix, d_wave, N, pop_number):
        def process_submatrix(args):
            cls, n_matrix, s_sub, d_sub, N = args
            return cls.lp_by_gp_sub(n_matrix, s_sub, d_sub, N)
        import time
        from concurrent.futures import ProcessPoolExecutor

        s_matrix = dict_to_numpy(s_matrix, N)
        d_wave = dict_to_numpy(d_wave, N)

        d_pop_list = create_submatrices(d_wave, pop_number)
        d_pop_list = split_until_limit(d_pop_list, 0.5, pop_number)

        # Split s_matrix
        s_pop_list = [s_matrix / pop_number for _ in range(len(d_pop_list))]

        # Prepare input parameters
        args_list = [(cls, n_matrix, s_pop_list[i], d_pop_list[i], N) for i in range(len(d_pop_list))]

        # Perform parallel computation
        with ProcessPoolExecutor() as executor:
            results = list(executor.map(process_submatrix, args_list))

        # Collect results
        f_list, u_list = zip(*results)
        f = np.sum(f_list, axis=0)
        utilization = cls.calculate_bandwidth_utilization(N, f, d_wave, n_matrix, s_matrix)

        return np.max(utilization), f
    @classmethod
    def lp_top_p(cls, n_matrix, s_matrix, d_wave, N, p, mask_matrix):
        import time
        import numpy as np

        # Convert input matrices to NumPy arrays
        s_matrix = dict_to_numpy(s_matrix, N)
        d_wave = dict_to_numpy(d_wave, N)

        # Initialize 3D traffic matrices
        f_direct = np.zeros((N, N, N))  # Store direct traffic
        f_optimized = np.zeros((N, N, N))  # Store optimized traffic

        # Flatten demands and find the top p%
        flat_indices = np.arange(d_wave.size)
        flat_demands = d_wave.flatten()

        top_p_count = int(len(flat_demands) * p / 100)
        top_p_indices = np.argsort(-flat_demands)[:top_p_count]  # Sort demands in descending order

        # Build the optimized demand matrix d_top_p
        d_top_p = np.zeros_like(d_wave)
        for idx in top_p_indices:
            i, j = divmod(idx, N)
            d_top_p[i, j] = d_wave[i, j]

        # Build the direct demand matrix d_direct
        d_direct = d_wave - d_top_p

        # Optimize the selected demands
        start_time = time.time()
        # f_partial, u = cls.lp_by_gp_sub(n_matrix, s_matrix, d_top_p, N)  # Assume this returns a 3D matrix f_partial
        f_partial, u = cls.lp_by_gp(n_matrix, s_matrix, d_top_p, N, mask_matrix)

        # print(f"Optimization Time: {time.time() - start_time}s")

        # Assign the optimized results to f_optimized
        f_optimized[:, :, :] = f_partial

        # Handle the remaining demands by assigning direct traffic
        for i in range(N):
            for j in range(N):
                if d_direct[i, j] > 0:
                    f_direct[i, j, j] = 1  # Write direct traffic into f[i, j, j]

        # Combine optimized and direct traffic
        f_final = f_optimized + f_direct

        # Compute bandwidth utilization
        utilization = cls.calculate_bandwidth_utilization(N, f_final, d_wave, n_matrix, s_matrix)

        return np.max(utilization), f_final




if __name__ == '__main__':
    pass
