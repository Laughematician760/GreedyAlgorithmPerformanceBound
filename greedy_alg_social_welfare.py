import numpy as np

def agent_initial_values(m, n, I):
    matrix = I[0] + (I[1]-I[0])*np.random.rand(m, n)
    return matrix

def upper_bound_matrix(initial_matrix):
    mask = (initial_matrix != -1)
    def rand_mult(x):
        return x*np.random.rand(*initial_matrix.shape)
    return np.where(mask, rand_mult(initial_matrix), initial_matrix)


def social_welfare_performance_bound(m, n, I):
    initial_values = agent_initial_values(m, n, I)
    looping_values = initial_values.copy()
    assigned_items = []
    greedy_vals = []
    bound_divisor = np.partition(initial_values.ravel(), -m)[-m:].sum()
    for i in range(m):
        stage_max = np.max(looping_values)
        greedy_vals += [stage_max]
        (row_index, column_index) = np.unravel_index(np.argmax(looping_values), looping_values.shape)
        assigned_items += [row_index]
        looping_values[:, column_index] = upper_bound_matrix(initial_values)[:, column_index]
        looping_values[assigned_items, :] = -1
    return sum(greedy_vals)/bound_divisor




