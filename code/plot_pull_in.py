"""Reproduce the article plot and compare k at fixed a.

Run: python code/plot_pull_in.py --a 0.5 --backend tikz
The default matplotlib backend also supports interactive notebook use.
"""
import argparse
import csv
import math
from pathlib import Path
import subprocess

from pull_in_model import omega_p_function

ROOT = Path(__file__).resolve().parents[1]
COLORS = ['#4334a5', '#4964ff', '#19b9e8', '#00d89d', '#70ef3b',
          '#a5e900', '#ffbf15', '#ff7915', '#ff4215', '#cf2000']
A_VALUES = [0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
K_MULTIPLIERS = [1.1, 1.5, 2, 3, 5]


def compute_curve(a, k, points=1201):
    if not 0 < a < 1:
        raise ValueError('a must be in (0, 1)')
    if not math.isfinite(k) or k <= 1 / math.pi:
        raise ValueError('k must be finite and greater than 1/pi')
    if points < 2:
        raise ValueError('At least two points are required')
    sigma = [10 ** (-2 + 6*i/(points-1)) for i in range(points)]
    values = []
    for s in sigma:
        gain = s*(1-a)
        y = omega_p_function(k, gain, 1.0, a/(1-a))/gain
        if not math.isfinite(y) or not math.sqrt(a)-1e-7 <= y <= 1+1e-7:
            raise ArithmeticError(f'Invalid frequency: a={a}, k={k}, sigma={s}, y={y}')
        values.append(y)
    return sigma, values


def make_curves(fixed_a=None, k_multipliers=K_MULTIPLIERS, points=1201):
    pairs = [(a, 2/math.pi) for a in A_VALUES] if fixed_a is None else [
        (fixed_a, m/math.pi) for m in k_multipliers]
    curves = []
    for i, (a, k) in enumerate(pairs):
        x, y = compute_curve(a, k, points)
        label = f'a={a:g}' if fixed_a is None else rf'k={k*math.pi:g}/\pi'
        color = COLORS[round(i*(len(COLORS)-1)/max(1, len(pairs)-1))]
        curves.append(dict(a=a, k=k, x=x, y=y, label=label, color=color))
    return curves


def write_data(curves, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    with stem.with_suffix('.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['a', 'k', 'sigma', 'omega_p_over_K_vco', 'lower_bound'])
        for c in curves:
            writer.writerows((c['a'], c['k'], x, y, math.sqrt(c['a']))
                             for x, y in zip(c['x'], c['y']))


def render_matplotlib(curves, stem, fixed_a=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.subplots_adjust(left=.10, bottom=.16, right=.74, top=.96)
    for c in curves:
        ax.semilogx(c['x'], c['y'], color=c['color'], lw=1.5, label=f"${c['label']}$")
        if fixed_a is None:
            bound = math.sqrt(c['a'])
            ax.axhline(bound, color=c['color'], ls='--', lw=1)
            ax.text(1.01, bound, f'{bound:.2f}', color=c['color'],
                    transform=ax.get_yaxis_transform(), va='center', fontsize=10)
    if fixed_a is not None:
        ax.axhline(math.sqrt(fixed_a), color='black', ls='--', lw=1.3,
                   label=rf'оценка $\sqrt{{a}}={math.sqrt(fixed_a):.3f}$')
    handles, labels = ax.get_legend_handles_labels()
    if fixed_a is None:
        handles += [Line2D([], [], color='gray'), Line2D([], [], color='gray', ls='--')]
        labels += ['точное значение', r'оценка $\sqrt{a}$']
    ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.12, 1),
              title=None if fixed_a is None else rf'$a={fixed_a:g}$')
    ax.set(xlim=(.01, 1e4), ylim=(0, 1.01),
           xlabel=r'$(\tau_1+\tau_2)K_{\mathrm{vco}}$',
           ylabel=r'$\omega_p/K_{\mathrm{vco}}$')
    ax.xaxis.label.set_size(18)
    ax.yaxis.label.set_size(18)
    ax.tick_params(labelsize=12)
    ax.grid(True, which='major', color='0.7', lw=.6)
    fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(stem.with_suffix('.png'), dpi=180, bbox_inches='tight')
    return fig


def render_tikz(curves, stem, fixed_a=None):
    """Standalone vector PDF via installed TikZ, without third-party Python packages."""
    lines = [r'\documentclass[12pt]{article}', r'\usepackage[T2A]{fontenc}',
             r'\usepackage[utf8]{inputenc}', r'\usepackage{amsmath,tikz}',
             r'\usepackage[paperwidth=25cm,paperheight=13cm,margin=0cm]{geometry}',
             r'\pagestyle{empty}', r'\begin{document}', r'\noindent',
             r'\begin{tikzpicture}[x=1cm,y=1cm]',
             r'\path[use as bounding box] (-1.95,-1.2) rectangle (22.65,11.3);']
    for i in range(7):
        x = i*16/6
        lines += [rf'\draw[gray!60,thin] ({x},0) -- ({x},10);',
                  rf'\node[below] at ({x},0) {{$10^{{{i-2}}}$}};']
    for j in range(6):
        lines += [rf'\draw[gray!60,thin] (0,{2*j}) -- (16,{2*j});',
                  rf'\node[left] at (0,{2*j}) {{{j/5:.1f}}};']
    lines += [r'\draw (0,0) rectangle (16,10.1);',
              r'\node at (8,-.85) {\Large $(\tau_1+\tau_2)K_{\mathrm{vco}}$};',
              r'\node[rotate=90] at (-1.25,5) {\Large $\omega_p/K_{\mathrm{vco}}$};']
    if fixed_a is not None:
        lines.append(rf'\node[anchor=west] at (18,10) {{$a={fixed_a:g}$}};')
    for i, c in enumerate(curves):
        lines.append(rf'\definecolor{{curve{i}}}{{HTML}}{{{c["color"][1:]}}}')
        coordinates = ' '.join(f'({(math.log10(x)+2)*16/6:.6f},{y*10:.6f})'
                               for x, y in zip(c['x'], c['y']))
        lines.append(rf'\draw[curve{i},line width=.75pt] plot coordinates {{{coordinates}}};')
        ly = 9.6-i*.65 if fixed_a is None else 9.2-i*.65
        lines += [rf'\draw[curve{i},line width=.75pt] (18,{ly}) -- (18.7,{ly});',
                  rf'\node[anchor=west] at (18.85,{ly}) {{${c["label"]}$}};']
        if fixed_a is None:
            b = math.sqrt(c['a'])
            lines += [rf'\draw[curve{i},dashed] (0,{10*b}) -- (16,{10*b});',
                      rf'\node[curve{i},anchor=west] at (16.05,{10*b}) {{{b:.2f}}};']
    ly -= .75
    lines += [rf'\draw[gray] (18,{ly}) -- (18.7,{ly});',
              rf'\node[anchor=west] at (18.85,{ly}) {{точное значение}};']
    ly -= .65
    lines += [rf'\draw[dashed] (18,{ly}) -- (18.7,{ly});',
              rf'\node[anchor=west] at (18.85,{ly}) {{оценка $\sqrt{{a}}$}};']
    if fixed_a is not None:
        b = math.sqrt(fixed_a)
        lines += [rf'\draw[black,dashed,line width=.8pt] (0,{10*b}) -- (16,{10*b});',
                  rf'\node[anchor=west] at (16.05,{10*b}) {{{b:.3f}}};']
    lines += [r'\end{tikzpicture}', r'\end{document}']
    stem.with_suffix('.tex').write_text('\n'.join(lines), encoding='utf-8')
    result = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                             stem.with_suffix('.tex').name], cwd=stem.parent,
                            capture_output=True, text=True, errors='replace')
    if result.returncode:
        raise RuntimeError(result.stdout[-4000:])
    subprocess.run(['pdftoppm', '-scale-to', '1800', '-png', '-singlefile',
                    str(stem.with_suffix('.pdf')), str(stem)], check=True)


def plot_comparison(fixed_a=None, k_multipliers=K_MULTIPLIERS,
                    backend='matplotlib', points=1201):
    a_tag = f'{fixed_a:g}'.replace('.', 'p') if fixed_a is not None else ''
    name = 'pull_in_reference' if fixed_a is None else f'pull_in_fixed_a_{a_tag}'
    stem = ROOT/'code'/'output'/name
    curves = make_curves(fixed_a, k_multipliers, points)
    write_data(curves, stem)
    renderer = render_matplotlib if backend == 'matplotlib' else render_tikz
    result = renderer(curves, stem, fixed_a)
    print(stem.with_suffix('.pdf'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a', type=float, default=.5)
    parser.add_argument('--k-pi', nargs='+', type=float, default=K_MULTIPLIERS,
                        help='Values of pi*k (each greater than 1)')
    parser.add_argument('--backend', choices=['matplotlib', 'tikz'], default='matplotlib')
    args = parser.parse_args()
    plot_comparison(backend=args.backend)
    plot_comparison(args.a, args.k_pi, backend=args.backend)
