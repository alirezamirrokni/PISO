import numba as nb
import numpy as np


@nb.njit(cache=True, fastmath=True)
def make_problem(dimension, seed, hidden_smoothness):
    np.random.seed(seed)
    scale = 1 / np.sqrt(dimension)
    shift = scale * np.random.standard_normal(dimension)
    phase = 2 * np.pi * np.random.random(dimension)
    linear = np.random.standard_normal(dimension)
    linear *= 0.5 / np.sqrt((linear ** 2).sum())
    curvature = np.empty(dimension)
    for i in range(dimension):
        curvature[i] = (1 - hidden_smoothness) * 10 ** (-1.0 * i / (dimension - 1))
    return curvature, shift, phase, linear, scale, hidden_smoothness


@nb.njit(cache=True, fastmath=True)
def objective(x, problem, hidden_only=False):
    curvature, shift, phase, linear, scale, smoothness = problem
    value = 0.0
    diagonal = np.sqrt(0.5)
    for i in range(x.size):
        if hidden_only:
            value += linear[i] * x[i]
        else:
            t = (x[i] - shift[i]) / scale
            value += curvature[i] * scale * scale * (0.25 * t * t + 0.5 * (np.sqrt(1 + t * t) - 1)) + linear[i] * x[i]
    for i in range(0, x.size - 1, 2):
        plus = diagonal * (x[i] + x[i + 1])
        minus = diagonal * (x[i] - x[i + 1])
        value += smoothness * scale * scale * (np.cos(plus / scale + phase[i]) + np.cos(minus / scale + phase[i + 1]))
    if x.size % 2:
        value += smoothness * scale * scale * np.cos(x[-1] / scale + phase[-1])
    return value


@nb.njit(cache=True, fastmath=True)
def gradients(x, problem, known, hidden):
    curvature, shift, phase, linear, scale, smoothness = problem
    diagonal = np.sqrt(0.5)
    for i in range(x.size):
        t = (x[i] - shift[i]) / scale
        known[i] = curvature[i] * scale * (0.5 * t + 0.5 * t / np.sqrt(1 + t * t))
        hidden[i] = linear[i]
    for i in range(0, x.size - 1, 2):
        plus = diagonal * (x[i] + x[i + 1])
        minus = diagonal * (x[i] - x[i + 1])
        first = -smoothness * scale * np.sin(plus / scale + phase[i])
        second = -smoothness * scale * np.sin(minus / scale + phase[i + 1])
        hidden[i] += diagonal * (first + second)
        hidden[i + 1] += diagonal * (first - second)
    if x.size % 2:
        hidden[-1] -= smoothness * scale * np.sin(x[-1] / scale + phase[-1])


@nb.njit(cache=True, fastmath=True)
def directional_difference(x, direction, radius, noise, problem, cross_evaluation=False):
    # Independent Gaussian noise on the two deployments has this difference law.
    # Holding the decision fixed cancels k(x) between the two observations.
    return (objective(x + radius * direction, problem, cross_evaluation)
            - objective(x - radius * direction, problem, cross_evaluation)
            + noise * np.sqrt(2.0) * np.random.standard_normal()) / (2 * radius)
