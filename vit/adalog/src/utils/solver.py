from mip import Model, minimize, xsum
import numpy as np
import logging
logger = logging.getLogger('I2LP.solver')

def mip_update_blocks(problem, resource_constraint, combination_list=None, mip_num_update_blocks=None):

    bits_list = [blocks_problem['param'] for blocks_problem in problem]

    # solve the problem by MIP (Mixed Integer Programming)
    m = Model()
    total_value    = 0
    total_resource = 0
    x_list = []
    for param_idx, param_info in enumerate(problem):
        num = len(param_info["param"])
        x = m.add_var_tensor((num, ), f"x{param_idx}", var_type="B")
        total_value    += xsum(np.array(param_info["value"]   ) * x)
        total_resource += xsum(np.array(param_info["resource"]) * x)
        m += xsum(x) == 1 # only one choice is selected (one-hot constraint)
        x_list.append(x)
    m.objective = minimize(total_value)        # define the objective function
    m += total_resource <= resource_constraint # define the resource constraint

    if mip_num_update_blocks is not None:
        m += xsum([x_list[i][bits_list[i].index(combination_list[i])] for i in range(len(combination_list))]) >= len(combination_list) - mip_num_update_blocks

    m.verbose = 0
    m.max_seconds = 60 # set the time limit to 60 seconds
    m.optimize() # run the optimization

    # get the best solution
    best_value       = 0
    best_resource    = 0
    best_combination = []

    for param_idx, param_info in enumerate(problem):
        selected_idx = None
        for dim_idx in range(len(param_info["param"])):
            if np.isclose(x_list[param_idx][dim_idx].x, 1.0):
                selected_idx = dim_idx
                break
        if selected_idx is None:
            raise ValueError(f"[ERROR] No bit selection found for param_idx={param_idx} with param_info={param_info}")

        value    = param_info["value"][selected_idx]
        resource = param_info["resource"][selected_idx]

        best_value    += value
        best_resource += resource
        best_combination.append(param_info['param'][selected_idx])
        logger.info(f"[CHECK] {param_info['name']} → selected_bit={param_info['param'][selected_idx]}, Δq={value:.6f}, min_Δq={min(param_info['value']):.6f}")

    return best_value, best_resource, best_combination
