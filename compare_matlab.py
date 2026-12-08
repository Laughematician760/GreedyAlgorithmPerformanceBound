import numpy as np
from greedy_alg_social_welfare import social_welfare_performance_bound, rng
from scipy.io import loadmat

results = np.load("set_results_t1000_seed0.npy")
print("python:", results.shape)

data = loadmat("SocialWelfareSetData60x1000.mat")
print(data.keys())

mat = data["ans"]
print("matlab:", mat.shape)
print(mat[:2, :5])

r = [social_welfare_performance_bound(60, 1, (0, 100), rng) for _ in range(1000)]
print("python n=1:", np.mean(r), "  matlab row 0:", mat[0].mean())


mat_mean = mat[1:].mean(axis=1)
mat_std  = mat[1:].std(axis=1)
py_mean, py_std = results[:, 0], results[:, 1]
z = np.abs(py_mean - mat_mean) / np.sqrt(py_std**2/1000 + mat_std**2/1000)
print("max z:", z.max(), " count above 2:", (z > 2).sum(), " above 3:", (z > 3).sum())