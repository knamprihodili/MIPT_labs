# -*- coding: utf-8 -*-
"""Замена нужных функций scipy на чистом numpy — на случай, если scipy не установлен.
Используются: hilbert, uniform_filter1d, find_peaks, least_squares."""
import numpy as np


def hilbert(x):
    """Аналитический сигнал (как scipy.signal.hilbert)."""
    x = np.asarray(x, float)
    N = x.size
    X = np.fft.fft(x)
    h = np.zeros(N)
    if N % 2 == 0:
        h[0] = h[N // 2] = 1
        h[1:N // 2] = 2
    else:
        h[0] = 1
        h[1:(N + 1) // 2] = 2
    return np.fft.ifft(X * h)


def uniform_filter1d(x, size):
    """Скользящее среднее с отражением на краях (mode='reflect', как в scipy)."""
    x = np.asarray(x, float)
    size = int(size)
    left = size // 2
    right = size - 1 - left
    xp = np.concatenate([x[left - 1::-1] if left else x[:0], x, x[:-right - 1:-1] if right else x[:0]])
    c = np.concatenate([[0.0], np.cumsum(xp)])
    return (c[size:] - c[:-size]) / size


def find_peaks(x, prominence=0.0):
    """Локальные максимумы с заметностью не меньше prominence (как scipy.signal.find_peaks)."""
    x = np.asarray(x, float)
    cand = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    keep, prom = [], []
    for i in cand:
        l = i
        lmin = x[i]
        while l > 0 and x[l - 1] <= x[i]:
            l -= 1
            lmin = min(lmin, x[l])
        r = i
        rmin = x[i]
        while r < x.size - 1 and x[r + 1] <= x[i]:
            r += 1
            rmin = min(rmin, x[r])
        p = x[i] - max(lmin, rmin)
        if p >= prominence:
            keep.append(i)
            prom.append(p)
    return np.array(keep, int), {"prominences": np.array(prom)}


class _Result:
    pass


def least_squares(fun, x0, bounds=(-np.inf, np.inf), max_nfev=None, **kw):
    """Метод Левенберга–Марквардта с численным якобианом и учётом границ (обрезкой)."""
    x = np.asarray(x0, float).copy()
    lb, ub = (np.broadcast_to(np.asarray(b, float), x.shape) for b in bounds)
    x = np.clip(x, lb, ub)
    max_it = max_nfev or 100
    f = np.asarray(fun(x), float)
    cost = 0.5 * f @ f
    lam = 1e-3

    def jac(x, f):
        J = np.empty((f.size, x.size))
        for k in range(x.size):
            h = 1e-6 * max(abs(x[k]), 1e-3)
            xh = x.copy()
            xh[k] = xh[k] + h if xh[k] + h <= ub[k] else xh[k] - h
            J[:, k] = (np.asarray(fun(xh), float) - f) / (xh[k] - x[k])
        return J

    J = jac(x, f)
    for _ in range(max_it):
        A = J.T @ J
        g = J.T @ f
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
        xn = np.clip(x + step, lb, ub)
        fn = np.asarray(fun(xn), float)
        cn = 0.5 * fn @ fn
        if cn < cost:
            done = (cost - cn) < 1e-12 * max(cost, 1e-30) or np.all(np.abs(xn - x) < 1e-10 * (np.abs(x) + 1e-10))
            x, f, cost = xn, fn, cn
            lam = max(lam / 3, 1e-12)
            J = jac(x, f)
            if done:
                break
        else:
            lam *= 4
            if lam > 1e10:
                break
    r = _Result()
    r.x, r.fun, r.cost, r.jac = x, f, cost, J
    return r
