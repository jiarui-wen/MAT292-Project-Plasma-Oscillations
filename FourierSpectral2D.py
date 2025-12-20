import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 2D Fourier spectral solver (dimensionless)
# PDE: u_tt = 3 (u_xx + u_yy) - u
# Periodic BCs in x and y
# --------------------------------------------------

def laplacian_spec_2d(u, K2):
    # u_xx + u_yy in Fourier space: FFT2 -> multiply by -(kx^2+ky^2) -> IFFT2
    return np.fft.ifft2(-K2 * np.fft.fft2(u)).real

# ----------------------------
# domain and grid
# ----------------------------
L = 2 * np.pi
Nx = Ny = 256
dx = dy = L / Nx

x = np.linspace(0, L, Nx, endpoint=False)
y = np.linspace(0, L, Ny, endpoint=False)
X, Y = np.meshgrid(x, y, indexing="ij")

# ----------------------------
# spectral wave numbers
# ----------------------------
kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
KX, KY = np.meshgrid(kx, ky, indexing="ij")
K2 = KX**2 + KY**2

# ----------------------------
# time stepping (spectral-safe)
# ----------------------------
kmax2 = 2*(np.pi/dx)**2
dt_stable = 2.0 / np.sqrt(1.0 + 3.0*kmax2)

fac = 0.5                     # fraction of stability limit
dt = fac * dt_stable
t_end = 10.0

steps = int(np.ceil(t_end / dt))
t_end = steps * dt  # make final time land exactly on the last step

print(f"dx={dx:.3e}, dt_stable={dt_stable:.3e}, dt={dt:.3e}, steps={steps}, t_end={t_end:.3f}")

# ----------------------------
# Dispersive initial condition: Gaussian wave packet + kick
# ----------------------------
A = 1e-3
x0 = L/2
y0 = L/2
sigma = 0.4   # smaller -> more high-k content -> stronger dispersion

# carrier wave (dominant wavenumbers)
m0, n0 = 6, 4
kx0 = 2*np.pi*m0 / L
ky0 = 2*np.pi*n0 / L

gauss = np.exp(-((X-x0)**2 + (Y-y0)**2)/(2*sigma**2))
u0 = A * gauss * np.cos(kx0*(X-x0) + ky0*(Y-y0))

# "kick" to make motion more obvious
Omega0 = np.sqrt(1.0 + 3.0*(kx0**2 + ky0**2))
ut0 = -Omega0 * u0

# ----------------------------
# Snapshot times
# ----------------------------
snapshot_times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
snapshots = {0.0: u0.copy()}

# ----------------------------
# Initialize leapfrog with Taylor start
# ----------------------------
u_prev = u0.copy()
acc0 = 3.0 * laplacian_spec_2d(u0, K2) - u0
u_curr = u0 + dt * ut0 + 0.5 * dt**2 * acc0

t = 0.0
tol = 1e-12

# capture any snapshot times that are <= 0 (usually only 0.0)
for ts in snapshot_times:
    if ts not in snapshots and t + tol >= ts:
        snapshots[ts] = u_prev.copy()

# also capture snapshots that occur within the first step [0, dt]
for ts in snapshot_times:
    if ts not in snapshots and t + dt + tol >= ts:
        snapshots[ts] = u_curr.copy()

# ----------------------------
# Time loop + snapshot capture
# ----------------------------
for step in range(2, steps + 1):
    lap = laplacian_spec_2d(u_curr, K2)
    acc = 3.0 * lap - u_curr
    u_next = 2.0 * u_curr - u_prev + dt**2 * acc

    u_prev, u_curr = u_curr, u_next
    t += dt

    for ts in snapshot_times:
        if ts not in snapshots and t + tol >= ts:
            snapshots[ts] = u_curr.copy()

print(f"Finished at tau = {t:.3f}")

# safety check
missing = [ts for ts in snapshot_times if ts not in snapshots]
if missing:
    raise RuntimeError(f"Missing snapshots at times: {missing}")

# ----------------------------
# Fixed color scale across times (fair comparison)
# ----------------------------
vmax = max(np.max(np.abs(snapshots[ts])) for ts in snapshot_times)

# ----------------------------
# Plot snapshots in a grid
# ----------------------------
ncols = 3
nrows = int(np.ceil(len(snapshot_times) / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(12, 7), constrained_layout=True)
axes = np.array(axes).reshape(-1)

for ax, ts in zip(axes, snapshot_times):
    im = ax.pcolormesh(X, Y, snapshots[ts], shading="auto",
                       vmin=-vmax, vmax=vmax, cmap="RdBu")
    ax.set_title(rf"$\tau = {ts:g}$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")

# hide unused axes (if any)
for ax in axes[len(snapshot_times):]:
    ax.axis("off")

cbar = fig.colorbar(im, ax=axes[:len(snapshot_times)], shrink=0.9)
cbar.set_label(r"$u(x,y,\tau)$")

# fig.suptitle(rf"2D Fourier spectral snapshots ($\Delta\tau={dt:.3e}$)", y=1.02)
plt.show()
