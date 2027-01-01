import numba as nb
import numpy as np

from .problem import directional_difference, gradients, make_problem


TRACK, TRACKER, MEMORYLESS, BLACK_BOX, SMOOTH, GUIDE, CROSS = range(7)
METHODS = {
    "PISO": (TRACK, False, False),
    "PISOWarm": (TRACK, True, False),
    "PISOCross": (CROSS, False, False),
    "PISOCrossWarm": (CROSS, True, False),
    "GaussianPISO": (TRACK, False, True),
    "Tracker": (TRACKER, False, False),
    "TrackerWarm": (TRACKER, True, False),
    "PZOS": (MEMORYLESS, False, False),
    "ZOS": (BLACK_BOX, False, False),
    "ZOSMany": (BLACK_BOX, False, False),
    "PISOSmoothed": (SMOOTH, False, False),
    "GuidedZO": (GUIDE, False, True),
}
DIVERGENCE_SCORE = 1e6


@nb.njit(cache=True)
def diagnostic_value(squared_norm):
    # Use a finite penalty so unstable configurations cannot win the search.
    return min(squared_norm, DIVERGENCE_SCORE) if np.isfinite(squared_norm) else DIVERGENCE_SCORE


@nb.njit(cache=True, fastmath=True)
def trace(problem, seed, method, warm, gaussian, step, parameter, radius,
          warm_radius, noise, checkpoints, scores, deployments):
    dimension = problem[0].size
    np.random.seed(seed)
    x, momentum = np.zeros(dimension), np.zeros(dimension)
    known, hidden = np.zeros(dimension), np.zeros(dimension)
    direction, centre, auxiliary = np.zeros(dimension), np.zeros(dimension), np.zeros(dimension)
    residual = np.zeros(dimension)
    cross = method == CROSS
    uses_known = method in (TRACK, MEMORYLESS, SMOOTH, CROSS)
    tracking = method in (TRACK, TRACKER, SMOOTH, CROSS)
    count = int(parameter) if method in (MEMORYLESS, BLACK_BOX) else 1
    if method == GUIDE:
        update_cost = 3 if parameter < 1 else 2
    else:
        update_cost = 2 * count + int(uses_known) + int(method == SMOOTH)
    probe_radius = radius / np.sqrt(dimension)
    used, index = 0, 0
    budget = checkpoints[-1]

    if warm:
        warm_cost = 2 * dimension + int(uses_known and not cross)
        if warm_cost <= budget:
            basis = np.linalg.qr(np.random.standard_normal((dimension, dimension)))[0]
            if uses_known and not cross:
                gradients(x, problem, known, hidden)
            for j in range(dimension):
                column = basis[:, j].copy()
                derivative = directional_difference(x, column, warm_radius, noise, problem, cross)
                for i in range(dimension):
                    momentum[i] += derivative * column[i]
            if uses_known and not cross:
                momentum -= known
            used = warm_cost
        else:
            gradients(x, problem, known, hidden)
            scores[:] = diagnostic_value(((known + hidden) ** 2).sum())
            deployments[:] = 0
            return

    while index < checkpoints.size:
        gradients(x, problem, known, hidden)
        norm_sq, known_sq = 0.0, 0.0
        for i in range(dimension):
            norm_sq += (known[i] + hidden[i]) ** 2
            if method == GUIDE:
                known_sq += known[i] ** 2
        metric = diagnostic_value(norm_sq)
        # Until a full update fits, the current iterate is the available result.
        while index < checkpoints.size and used + update_cost > checkpoints[index]:
            scores[index] = metric
            # A warm start changes only the estimator state, not the iterate.
            deployments[index] = used if used <= checkpoints[index] else 0
            index += 1
        if index == checkpoints.size:
            break
        if metric >= DIVERGENCE_SCORE:
            scores[index:] = DIVERGENCE_SCORE
            deployments[index:] = used
            break
        used += update_cost

        if method == GUIDE:
            weight = np.random.standard_normal() * np.sqrt((1 - parameter) * dimension / max(known_sq, 1e-30))
            isotropic = np.sqrt(parameter)
            for i in range(dimension):
                direction[i] = isotropic * np.random.standard_normal() + weight * known[i]
            derivative = directional_difference(x, direction, probe_radius, noise, problem)
            for i in range(dimension):
                x[i] -= step * derivative * direction[i]
            continue

        if not uses_known:
            known[:] = 0.0
        if cross:
            centre[:] = 0.0
        elif method == SMOOTH:
            norm = 0.0
            for i in range(dimension):
                centre[i] = np.random.standard_normal()
                norm += centre[i] ** 2
            # The sphere-probe smoothing distribution is uniform in the ball.
            dilation = probe_radius if gaussian else probe_radius * np.sqrt(dimension) / np.sqrt(norm) * np.random.random() ** (1.0 / dimension)
            gradients(x + dilation * centre, problem, centre, auxiliary)
        else:
            centre[:] = known

        residual[:] = 0.0
        for _ in range(count):
            norm = 0.0
            for i in range(dimension):
                direction[i] = np.random.standard_normal()
                norm += direction[i] ** 2
            if not gaussian:
                direction *= np.sqrt(dimension / norm)
            derivative = directional_difference(x, direction, probe_radius, noise, problem, cross)
            prediction = 0.0
            for i in range(dimension):
                prediction += (centre[i] + momentum[i]) * direction[i]
            innovation = (derivative - prediction) / count
            for i in range(dimension):
                residual[i] += innovation * direction[i]
        for i in range(dimension):
            if tracking:
                momentum[i] += parameter * residual[i]
                x[i] -= step * (known[i] + momentum[i])
            else:
                x[i] -= step * (known[i] + residual[i])


@nb.njit(cache=True, parallel=True, fastmath=True)
def evaluate(method, warm, gaussian, dimension, smoothness, noise, radius, warm_radius,
             steps, parameters, seed_start, problem_count, oracle_seed_offset, checkpoints):
    shape = (steps.size, parameters.size, problem_count, checkpoints.size)
    scores = np.empty(shape)
    deployments = np.empty(shape, dtype=np.int64)
    for index in nb.prange(steps.size * parameters.size * problem_count):
        run = index % problem_count
        parameter = (index // problem_count) % parameters.size
        step = index // (problem_count * parameters.size)
        seed = seed_start + run
        problem = make_problem(dimension, seed, smoothness)
        trace(problem, oracle_seed_offset + seed, method, warm, gaussian, steps[step], parameters[parameter],
              radius, warm_radius, noise, checkpoints, scores[step, parameter, run], deployments[step, parameter, run])
    return scores, deployments
