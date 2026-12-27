"""Kalman update with a surrogate error that persists in time and a taper per well.

The data are in units of their measurement standard deviation, so C_d is the identity.  The surrogate error C_m comes from
the residuals (simulator minus surrogate) on rocks outside training: variance per datum averaged with the variance of its
well and phase, correlation exp(-dt / tau) within one well and phase, tau fitted to the residuals.  Each grid column is
updated in ensemble space with the information of every well tapered by its distance to the column (Gaspari-Cohn);
parameters without a position (fault multipliers) use all wells in full."""
import numpy as np
import torch


def gaspari_cohn(r):
    r = np.asarray(r, float)
    c = np.zeros_like(r)
    a = r <= 1.0
    b = (r > 1.0) & (r <= 2.0)
    x = r[a]
    c[a] = -0.25 * x**5 + 0.5 * x**4 + 0.625 * x**3 - 5.0 / 3.0 * x**2 + 1.0
    x = r[b]
    c[b] = x**5 / 12 - 0.5 * x**4 + 0.625 * x**3 + 5.0 / 3.0 * x**2 - 5.0 * x + 4.0 - 2.0 / (3.0 * x)
    return np.clip(c, 0.0, 1.0)


def fit_tau(Rc, series, day, edges=(1, 60, 180, 365, 730, 1500)):
    """e-folding time of the residuals' correlation, pooled over the well-phase series."""
    num, den = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    lag = np.zeros(len(edges) - 1)
    cnt = np.zeros(len(edges) - 1)
    for q in np.unique(series):
        m = series == q
        c = Rc[:, m].T @ Rc[:, m]
        s = np.sqrt(np.diag(c))
        L = np.abs(day[m][:, None] - day[m][None])
        for i in range(len(edges) - 1):
            x = (L >= edges[i]) & (L < edges[i + 1])
            num[i] += c[x].sum()
            den[i] += np.outer(s, s)[x].sum()
            lag[i] += L[x].sum()
            cnt[i] += x.sum()
    k = den > 0
    rho, lag = num[k] / den[k], lag[k] / np.maximum(cnt[k], 1)
    taus = np.geomspace(10.0, 1e4, 2000)
    err = ((np.exp(-lag[None] / taus[:, None]) - rho[None]) ** 2).sum(1)
    return float(taus[err.argmin()]), lag, rho


class LocalUpdate:
    def __init__(self, well, phase, day, wells_ij, nx, ny, nz, R, half, scale, device, seed):
        self.dev, self.well, self.n_w = device, np.asarray(well), len(wells_ij)
        self.n = len(self.well)
        series, day = self.well * 3 + np.asarray(phase), np.asarray(day, float)
        n = R.shape[0]
        Rc = (R - R.mean(0)) * np.sqrt((n + 1.0) / (n - 1.0))   # spread of a new rock about the mean of n
        self.tau, self.lag, self.rho = fit_tau(Rc, series, day)
        v = (Rc**2).mean(0)
        g = np.zeros_like(v)
        for q in np.unique(series):
            g[series == q] = v[series == q].mean()
        s = np.sqrt(scale * (0.5 * v + 0.5 * g))
        Cm = s[:, None] * s[None] * (series[:, None] == series[None]) * np.exp(-np.abs(day[:, None] - day[None]) / self.tau)
        self.cm_mean = float(np.diag(Cm).mean())
        self.C = self._t(np.eye(self.n) + Cm)
        self.L = torch.linalg.cholesky(self.C)
        self.idx = [torch.as_tensor(np.where(self.well == i)[0], device=device) for i in range(self.n_w)]
        self.Lw = [torch.linalg.cholesky(self.C[i][:, i]) if len(i) else None for i in self.idx]
        i, j = np.unravel_index(np.arange(nx * ny), (nx, ny), order="F")
        self.w_col = self._t(gaspari_cohn(np.stack([np.hypot(i - a, j - b) for a, b in wells_ij], 1) / float(half)))
        self.cols, self.nz = nx * ny, nz
        self.gen = torch.Generator(device=device).manual_seed(int(seed))

    def _t(self, x):
        return torch.as_tensor(np.asarray(x), device=self.dev, dtype=torch.float64)

    def noise(self, Ne):
        """Data perturbations from N(0, C), centred so that the ensemble mean is updated with the data themselves."""
        e = self.L @ torch.randn(self.n, Ne, generator=self.gen, device=self.dev, dtype=torch.float64)
        return e - e.mean(1, keepdim=True)

    def update(self, parts, G, d, alpha, positioned, noise=True, chunk=128):
        """parts: name -> (n_m, Ne); G: (n_d, Ne); d: (n_d,); returns the updated parts."""
        G, d = G.to(self.dev, torch.float64), d.to(self.dev, torch.float64).reshape(-1, 1)
        Ne, a = G.shape[1], float(alpha)
        S = (G - G.mean(1, keepdim=True)) / np.sqrt(Ne - 1)
        inn = d - G + (np.sqrt(a) * self.noise(Ne) if noise else 0.0)
        H = torch.zeros(self.n_w, Ne, Ne, device=self.dev, dtype=torch.float64)
        h = torch.zeros_like(H)
        for i, (ix, L) in enumerate(zip(self.idx, self.Lw)):
            if len(ix):
                W = torch.linalg.solve_triangular(L, S[ix], upper=False)
                H[i], h[i] = W.T @ W, W.T @ torch.linalg.solve_triangular(L, inn[ix], upper=False)
        eye = a * torch.eye(Ne, device=self.dev, dtype=torch.float64)
        out = {k: v.clone() for k, v in parts.items()}
        An = {k: (v.double() - v.double().mean(1, keepdim=True)) / np.sqrt(Ne - 1) for k, v in parts.items()}
        for s in range(0, self.cols, chunk):
            q = self.w_col[s:s + chunk]
            live = q.sum(1) > 0
            if not bool(live.any()):
                continue
            w = torch.zeros(len(q), Ne, Ne, device=self.dev, dtype=torch.float64)
            q = q[live]
            w[live] = torch.linalg.solve(eye + torch.einsum("cw,wij->cij", q, H), torch.einsum("cw,wij->cij", q, h))
            for k in positioned:
                c = torch.arange(s, min(s + chunk, self.cols), device=self.dev)
                cell = (c[:, None] + self.cols * torch.arange(self.nz, device=self.dev)[None])      # columns x layers
                out[k][cell.reshape(-1)] += torch.einsum("clm,cmn->cln", An[k][cell], w).reshape(-1, Ne).to(out[k].dtype)
        w = torch.linalg.solve(eye + H.sum(0), h.sum(0))
        for k in parts:
            if k not in positioned:
                out[k] += (An[k] @ w).to(out[k].dtype)
        return out
