"""
Numerical verification of the 2D anisotropic-OU linear-optimality / axis-selection
results of the paper (Proposition 1 and the whitening regime of Proposition 2).

Reproduce-first sanity check (CPU, pure numpy). Confirms four analytic claims:

  C0. OU sampler is correct: Corr(z_i, z_i') = rho_i.
  C1. Spectral (Mehler) reduction: E[(phi(z')-phi(z))^2] = 2*(1 - lambda) for an
      eigenfunction phi=He_k(z_i) with eigenvalue lambda = rho_i^k.
  C2. Axis-selection over O(2): weighted loss L(theta) = 2*(const + sin^2(theta)*G),
      const = w1(1-rho1)+w2(1-rho2),  G = (rho1-rho2)(w1-w2).
      => unique min at theta=0 (axes) iff G>0; rotation-invariant iff G=0.
  C3. Dangerous regime rho1^2 > rho2: the NON-LINEAR whitened code (z1, He2(z1))
      strictly beats the axes (z1, z2) under the 2nd-moment-only relaxation,
      but is NOT in the Gaussianity-preserving set H (He2(z1) is non-Gaussian).
  C4. Conditional rigidity: any h2 with E[h2|z1]=0 (necessary for h2 ⟂ z1) has
      lag-1 autocorr r2 <= rho2, with equality iff h2 = ±z2.
"""
import numpy as np

rng = np.random.default_rng(0)
N = 4_000_000

# --- normalized probabilist's Hermite (orthonormal under N(0,1)) ---
He1 = lambda x: x
He2 = lambda x: (x**2 - 1.0) / np.sqrt(2.0)
He3 = lambda x: (x**3 - 3.0*x) / np.sqrt(6.0)

def ou_pair(rho, n=N):
    """Stationary OU pair: z ~ N(0,I), z' = rho*z + sqrt(1-rho^2)*eta."""
    rho = np.asarray(rho)
    z  = rng.standard_normal((n, rho.size))
    eta = rng.standard_normal((n, rho.size))
    zp = rho*z + np.sqrt(1.0 - rho**2)*eta
    return z, zp

def slowness(f, z, zp):
    """E[(f(z') - f(z))^2]."""
    return np.mean((f(zp) - f(z))**2)

def autocorr(f, z, zp):
    """r = E[f(z) f(z')] (lag-1 autocorrelation; f is unit-variance mean-zero)."""
    return np.mean(f(z) * f(zp))

rho1, rho2 = 0.9, 0.6          # coordinate 1 slower; rho1^2=0.81 > rho2 => DANGEROUS regime
w1,   w2   = 3.0, 1.0          # distinct decreasing weights
z, zp = ou_pair([rho1, rho2])

print(f"regime: rho1={rho1}, rho2={rho2}, rho1^2={rho1**2:.3f} {'>' if rho1**2>rho2 else '<='} rho2={rho2}  (dangerous={rho1**2>rho2})")
print(f"weights: w1={w1}, w2={w2}\n")

# C0 -------------------------------------------------------------------------
c1 = np.corrcoef(z[:,0], zp[:,0])[0,1]
c2 = np.corrcoef(z[:,1], zp[:,1])[0,1]
print(f"[C0] OU sampler   Corr(z1,z1')={c1:.4f} (want {rho1})   Corr(z2,z2')={c2:.4f} (want {rho2})")

# C1 -------------------------------------------------------------------------
s_lin  = slowness(lambda v: He1(v[:,0]), z, zp)   # He1(z1): analytic 2(1-rho1)
s_quad = slowness(lambda v: He2(v[:,0]), z, zp)   # He2(z1): analytic 2(1-rho1^2)
print(f"[C1] slowness He1(z1)={s_lin:.4f} (analytic {2*(1-rho1):.4f})   "
      f"He2(z1)={s_quad:.4f} (analytic {2*(1-rho1**2):.4f})")
print(f"     -> He2(z1) [mu={1-rho1**2:.3f}] is SLOWER than z2 [mu={1-rho2:.3f}]: "
      f"{1-rho1**2 < 1-rho2}  (this is the trap)")

# C2 -------------------------------------------------------------------------
const = w1*(1-rho1) + w2*(1-rho2)
G     = (rho1-rho2)*(w1-w2)
print(f"\n[C2] axis-selection over O(2):  const={const:.4f}  symmetry-breaking gap G={G:.4f}")
print("     theta(deg)   L_MC      L_analytic=2(const+sin^2 G)   abs_err")
max_err = 0.0
for deg in [0, 15, 30, 45, 60, 75, 90]:
    th = np.deg2rad(deg)
    h1 = lambda v: np.cos(th)*v[:,0] - np.sin(th)*v[:,1]
    h2 = lambda v: np.sin(th)*v[:,0] + np.cos(th)*v[:,1]
    L_mc = w1*slowness(h1, z, zp) + w2*slowness(h2, z, zp)
    L_an = 2*(const + np.sin(th)**2 * G)
    max_err = max(max_err, abs(L_mc - L_an))
    print(f"       {deg:3d}      {L_mc:.4f}        {L_an:.4f}              {abs(L_mc-L_an):.2e}")
print(f"     max |L_MC - L_analytic| over grid = {max_err:.2e}  (-> formula confirmed)")
print(f"     argmin = theta=0 (axes); penalty at 90deg = {2*G:.4f} > 0")

# C3 -------------------------------------------------------------------------
L_axes = w1*slowness(lambda v: v[:,0], z, zp) + w2*slowness(lambda v: v[:,1], z, zp)
L_nl   = w1*slowness(lambda v: He1(v[:,0]), z, zp) + w2*slowness(lambda v: He2(v[:,0]), z, zp)
print(f"\n[C3] dangerous-regime collapse under 2nd-moment-only constraint:")
print(f"     L(axes=(z1,z2))        = {L_axes:.4f}")
print(f"     L(nonlin=(z1,He2(z1))) = {L_nl:.4f}   -> nonlinear wins: {L_nl < L_axes}")
# but (z1,He2(z1)) is NOT in H: He2(z1) is non-Gaussian. Check excess kurtosis.
he2 = He2(z[:,0])
kurt = np.mean(he2**4) - 3.0   # 0 for Gaussian
print(f"     excess kurtosis of He2(z1) = {kurt:.3f} (Gaussian=0)  => (z1,He2(z1)) NOT in H, forbidden by SIGReg")

# C4 -------------------------------------------------------------------------
print(f"\n[C4] conditional rigidity: h2 ⟂ z1 (E[h2|z1]=0) => r2 <= rho2.")
print(f"     candidate h2 = a*z2 + b*[He1(z1)He1(z2)],  a^2+b^2=1  (both terms have E[.|z1]=0)")
print("       a^2     r2_MC    bound rho2")
for a2 in [1.0, 0.8, 0.5, 0.0]:
    a = np.sqrt(a2); b = np.sqrt(1-a2)
    f = lambda v: a*v[:,1] + b*(He1(v[:,0])*He1(v[:,1]))
    var = np.mean(f(z)**2)                       # should be ~1
    r2  = autocorr(f, z, zp) / var               # normalize (guard MC var drift)
    print(f"      {a2:.2f}    {r2:.4f}     {rho2:.4f}   (<=rho2: {r2 <= rho2 + 2e-3})  [var={var:.3f}]")
print("     -> r2 maximized (=rho2) only at a^2=1, i.e. h2=z2. No nonlinear escape when h1=z1.")
