"""Independent checks for 2026-AiT-Dudkin (pull-in / lock-in Lyapunov estimates)."""
from sympy import *
import numpy as np
from scipy.optimize import brentq

out = []

def log(msg):
    out.append(msg)
    print(msg)

tau1, tau2, Kvco, T = symbols('tau1 tau2 K_vco T', positive=True)
y, phi = symbols('y varphi', real=True)
eta = 1/(2*tau2)
kappa0 = (tau1 + 2*tau2)/(tau2*Kvco)
eps0 = T/(tau2*Kvco**2)
thetadot = -Kvco*(y/T + tau2/T*phi)
LHS = 2*eta*y*(-y/T + tau1/T*phi) + kappa0*thetadot*phi + eps0*thetadot**2 + phi**2
log('Vdot identity residual: ' + str(simplify(LHS.subs(T, tau1+tau2))))

bound = simplify((4*eps0/kappa0**2).subs(T, tau1+tau2))
log('nu^2 PSD bound: ' + str(bound))

a = tau2/(tau1+tau2)
rho = sqrt(tau2*(tau1+tau2))/(tau1+2*tau2)
log('rho - sqrt(a)/(1+a): ' + str(simplify(rho - sqrt(a)/(1+a))))
g = symbols('gamma', positive=True)
log('rho factor residual: ' + str(simplify((rho*g**2 - g + rho) - rho*(g-sqrt(a))*(g-1/sqrt(a)))))
log('rho(1+a)/sqrt(a): ' + str(simplify(rho*(1+a)/sqrt(a))))

gamma = symbols('gamma')
J = pi*((gamma**2/2 + gamma + S(1)/2) + (S(1)/2 - gamma + gamma**2/2))
log('Bakayev-Guzh J: ' + str(simplify(J)))
log('nu: ' + str(simplify(2*pi*gamma/J)))

M, N, k = symbols('M N k', positive=True)
Mk = M*k
Psi = Mk*g**2*(1+g**2) + 2*N*g**2*(g-1)**2 - N*k*pi*(1-g**2)**2/2
P = 4*Mk + 8*N - 2*N*k*pi
Q = 12*N
R = 2*Mk + 4*N + 2*N*k*pi
p = P*g**2 - Q*g + R
log("Psi'/g - p residual: " + str(simplify(diff(Psi, g)/g - p)))
log('p(1) (expect 6Mk): ' + str(simplify(p.subs(g, 1))))

k_s = symbols('k', positive=True)
g = symbols('gamma', positive=True)
s = symbols('s')
theta_s = pi - g*(pi - 1/k_s)
I2 = ((1+g)**2/(1+g**2))*(
    - (theta_s**2 - (1/k_s)**2)/(2*(pi - 1/k_s))
    + (pi/(pi - 1/k_s) - g)*(theta_s - 1/k_s)
) + (1-g)**2*(1+2*g)/(2*k_s*(1+g**2))
target = pi*(1-g**2)**2/(2*(1+g**2)) - g**2*(1-g)**2/(2*k_s*(1+g**2))
log('I(theta_s) vs c*/kappa0 - zeta/kappa0 residual: ' + str(simplify(I2 - target)))

I_sym = ((1-g)**2/(1+g**2))*integrate(k_s*s - g, (s, 0, -g/k_s))
log('I(-gamma/k): ' + str(simplify(I_sym)))
log('I(-gamma/k) expected: ' + str(simplify(3*g**2*(g-1)**2/(2*k_s*(1+g**2)))))
I0 = ((g-1)**2/(1+g**2))*(k_s*(g/k_s)**2/2 - g*(g/k_s))
log('I(gamma/k)=I0: ' + str(simplify(I0)))

# E' < 0 analytically: both summands negative for gamma2 in [0,1), gamma_l in (0,1)
A, N2, kk, gl = symbols('A N k gamma_l', positive=True)
g2 = symbols('gamma2', nonnegative=True)
term1 = simplify(diff((N2*pi/2)*((1+g2)/(g2+gl))**2, g2))
term2 = simplify(diff(-A*(1+g2**2)/(1-g2)**2, g2))
log('E term1 (factor (gamma_l-1)<0): ' + str(term1))
log('E term2 simplified: ' + str(term2))

def E_of(gamma2, gamma_l, A, N, k):
    return (N*np.pi/2)*((1+gamma2)/(gamma2+gamma_l))**2 - N/(2*k) - A*(1+gamma2**2)/(1-gamma2)**2

for a_v, sigma, k_v in [(0.5, 10, 1.5), (0.2, 1, 2/np.pi), (0.8, 100, 3), (0.1, 5, 1)]:
    A_v = (1-a_v)**2/(2*a_v)
    N_v = (a_v+1)/(a_v*sigma)
    M_v = 2*(1-a_v)**2/a_v
    geq = brentq(lambda gv: M_v*k_v*gv**2*(1+gv**2) + 2*N_v*gv**2*(gv-1)**2
                 - N_v*k_v*np.pi*(1-gv**2)**2/2, 1e-8, 1-1e-8)
    glv = min(a_v**0.5, geq)
    xs = np.linspace(0, max(glv - 1e-8, 1e-8), 200)
    Es = np.array([E_of(x, glv, A_v, N_v, k_v) for x in xs])
    log(f'E decr a={a_v} sigma={sigma} k={k_v:.4g}: geq={geq:.6g} gl={glv:.6g} decr={bool(np.all(np.diff(Es)<=1e-9))}')

Path = __import__('pathlib').Path
Path('/workspace/dudkin-review-2026-12-07/ai-review/verification.txt').write_text('\n'.join(out) + '\n', encoding='utf-8')
print('wrote verification.txt')
