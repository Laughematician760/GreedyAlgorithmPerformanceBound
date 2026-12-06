import numpy as np

import random

def agent_initial_values(m, n, I):
    matrix = I[0] + (I[1]-I[0])*np.random.rand(m, n)
    return matrix

def upper_bound_matrix(initial_matrix):
    mask = (initial_matrix != -1)
    def rand_mult(x):
        return x*np.random.rand(*initial_matrix.shape)
    return np.where(mask, rand_mult(initial_matrix), initial_matrix)


print(upper_bound_matrix(agent_initial_values(3, 2, [0, 20])))