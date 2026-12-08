import numpy as np

rng = np.random.default_rng(0)

def agent_initial_values(m, n, I, rng):
    matrix = I[0] + (I[1]-I[0])*rng.random((m, n))
    return matrix

def upper_bound_matrix(initial_matrix, rng):
    mask = (initial_matrix != -1)
    def rand_mult(x, rng):
        return x*rng.random(initial_matrix.shape)
    return np.where(mask, rand_mult(initial_matrix, rng), initial_matrix)


def social_welfare_performance_bound(m, n, I, rng):
    initial_values = agent_initial_values(m, n, I, rng)
    looping_values = initial_values.copy()
    assigned_items = []
    greedy_vals = []
    bound_divisor = np.partition(initial_values.ravel(), -m)[-m:].sum()
    for i in range(m):
        stage_max = np.max(looping_values)
        greedy_vals += [stage_max]
        (row_index, column_index) = np.unravel_index(np.argmax(looping_values), looping_values.shape)
        assigned_items += [row_index]
        looping_values[:, column_index] = upper_bound_matrix(initial_values, rng)[:, column_index]
        looping_values[assigned_items, :] = -1
    return sum(greedy_vals)/bound_divisor


def average_social_welfare_performance_bound(m, n, I, t, rng):
    mean_and_std = []
    for i in range(2, n+1):
        test_vals = []
        for j in range(1, t+1):
            test_vals += [social_welfare_performance_bound(m, i, I, rng)]
        test_val_mean = np.mean(test_vals)
        test_val_std = np.std(test_vals)
        test_val_std_err = test_val_std/np.sqrt(t)
        mean_and_std += [(test_val_mean, test_val_std, test_val_std_err)]
    return mean_and_std

if __name__ == "__main__":
    results = np.array(average_social_welfare_performance_bound(60, 60, (0, 100), 1000, rng))
    np.save("set_results_t1000_seed0.npy", results)   
    results = np.load("set_results_t1000_seed0.npy") 




