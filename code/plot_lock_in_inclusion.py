"""Generate the phase-plane figure for a=0.5, sigma=10, k=1.5, gamma=0."""

import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = 10
k = 1.5
b = 1 / k
q = 1 / (math.pi - b)

tau1 = 0.5
tau2 = 0.5
T = tau1 + tau2


def detector(theta):
    phase = (theta + b) % math.tau - b
    return k * phase if phase <= b else q * (math.pi - phase)


def rhs(theta, x):
    p = detector(theta)
    dx = (-x + tau1 * p) / T
    dtheta = -K * (x + tau2 * p) / T
    return dtheta, dx


def stable_upper_branch():
    """Ветвь W^s из S_-(-pi,0) вверх-вправо до theta=pi (интегрирование назад по времени)."""
    trace = -1 / T + K * tau2 * q / T
    disc = math.sqrt(trace**2 + 4 * K * q / T)
    lam_s = (trace - disc) / 2
    slope = tau2 * q - lam_s * T / K

    eps = 1e-4
    theta = -math.pi + eps
    x = slope * eps
    pts = [(-math.pi, 0.0), (theta, x)]

    ds = 0.0005
    while theta < math.pi:
        k1t, k1x = rhs(theta, x)
        k1t, k1x = -k1t, -k1x
        k2t, k2x = rhs(theta + ds * k1t / 2, x + ds * k1x / 2)
        k2t, k2x = -k2t, -k2x
        k3t, k3x = rhs(theta + ds * k2t / 2, x + ds * k2x / 2)
        k3t, k3x = -k3t, -k3x
        k4t, k4x = rhs(theta + ds * k3t, x + ds * k3x)
        k4t, k4x = -k4t, -k4x

        theta_new = theta + ds * (k1t + 2 * k2t + 2 * k3t + k4t) / 6
        x_new = x + ds * (k1x + 2 * k2x + 2 * k3x + k4x) / 6

        if theta_new >= math.pi:
            if abs(theta_new - theta) > 1e-12:
                f = (math.pi - theta) / (theta_new - theta)
                x_pi = x + f * (x_new - x)
            else:
                x_pi = x_new
            pts.append((math.pi, x_pi))
            break

        theta, x = theta_new, x_new
        pts.append((theta, x))

    return pts


def lock_in_path():
    """Замкнутая граница D_lock-in в полосе [-pi, pi]."""
    upper = stable_upper_branch()
    step = max(1, len(upper) // 120)
    up = upper[::step]
    if up[-1] != upper[-1]:
        up.append(upper[-1])

    lower = [(-th, -x) for th, x in up]
    return up + lower


def level():
    """Уровень V_0 = c*(0), область B_{c*}."""
    c = (tau1 + 2 * tau2) / (tau2 * K) * math.pi / 2
    edge = math.pi
    top = []
    for i in range(201):
        theta = edge * (i / 100 - 1)
        t = abs(theta)
        integral = k * t * t / 2 if t <= b else math.pi / 2 - q * (math.pi - t) ** 2 / 2
        x2 = 2 * tau2 * (c - (tau1 + 2 * tau2) / (tau2 * K) * integral)
        top.append((theta, math.sqrt(max(0.0, x2))))
    return top + [(theta, -x) for theta, x in reversed(top)]


def trajectory(theta0, x0, max_theta=4.3, stop_r=0.12, max_steps=40000):
    theta, x = theta0, x0
    pts = [(theta, x)]
    dt = 0.0005

    for _ in range(max_steps):
        k1t, k1x = rhs(theta, x)
        k2t, k2x = rhs(theta + dt * k1t / 2, x + dt * k1x / 2)
        k3t, k3x = rhs(theta + dt * k2t / 2, x + dt * k2x / 2)
        k4t, k4x = rhs(theta + dt * k3t, x + dt * k3x)
        theta += dt * (k1t + 2 * k2t + 2 * k3t + k4t) / 6
        x += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6

        if abs(theta) > max_theta or math.hypot(theta, x) < stop_r:
            break

        if len(pts) < 2 or math.hypot(theta - pts[-1][0], x - pts[-1][1]) > 0.04:
            pts.append((theta, x))

    pts.append((theta, x))
    return pts


def coordinates(points):
    return ' '.join(f'({theta:.5f},{x:.5f})' for theta, x in points)


def main():
    template = ROOT / 'images/lock_in_inclusion.tex'
    source = template.read_text(encoding='utf-8')

    for token in ('LOCK_IN_PATH', 'TRAJ_1', 'TRAJ_2', 'TRAJ_3', 'TRAJ_4', 'TRAJ_5'):
        if token not in source:
            raise SystemExit(
                f"В {template} нет плейсхолдера {token}. "
                "Замените images/lock_in_inclusion.tex на новую версию."
            )

    source = source.replace('LEVEL_POINTS', coordinates(level()))
    source = source.replace('LOCK_IN_PATH', coordinates(lock_in_path()))

    # Внутри D_lock-in (без проскальзывания)
    source = source.replace('TRAJ_1', coordinates(trajectory(-1.2, 0.25)))
    source = source.replace('TRAJ_2', coordinates(trajectory(1.2, -0.25)))
    source = source.replace('TRAJ_3', coordinates(trajectory(-2.3, 0.15)))

    # Снаружи D_lock-in (проскальзывание через ±pi)
    source = source.replace('TRAJ_4', coordinates(trajectory(0.0, 1.35)))
    source = source.replace('TRAJ_5', coordinates(trajectory(0.0, -1.35)))

    build = ROOT / 'out'
    build.mkdir(exist_ok=True)
    tex = build / 'lock_in_inclusion.tex'
    tex.write_text(source, encoding='utf-8')

    proc = subprocess.run(
        ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', tex.name],
        cwd=build,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        log = build / 'lock_in_inclusion.log'
        if log.exists():
            print('--- LOG TAIL ---')
            print(log.read_text(encoding='utf-8', errors='replace')[-4000:])
        raise SystemExit(proc.returncode)

    (ROOT / 'images/lock_in_inclusion.pdf').write_bytes(
        tex.with_suffix('.pdf').read_bytes()
    )


if __name__ == '__main__':
    main()