"""Turn results/results.json into results/summary.md and per-sweep plots."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = './results'
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']   # validated categorical slots 1-4
INK, MUTED, GRID = '#1f1f1e', '#6b6a63', '#e6e5e0'


def table(rows):
    lines = ['| Run | Batch | LR | Final test acc | Best test acc (epoch) | Final train acc | Final train loss | Time (s) |',
             '|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['name']} | {r['batch']} | {r['lr']:g} | **{r['final_test_acc']:.2f}%** | "
                     f"{r['best_test_acc']:.2f}% ({r['best_epoch']}) | {r['final_train_acc']:.2f}% | "
                     f"{r['final_train_loss']:.3f} | {r['seconds']} |")
    return '\n'.join(lines)


def plot(group, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], 'train_loss', 'Training loss'),
                           (axes[1], 'test_acc', 'Test accuracy (%)')]:
        for r, c in zip(rows, COLORS):
            ys = r[key]
            ax.plot(range(len(ys)), ys, color=c, lw=2, label=r['name'])
        # direct end labels, pushed apart so they never overlap
        lo, hi = ax.get_ylim()
        gap = 0.06 * (hi - lo)
        ends = sorted(((r[key][-1], r['name']) for r in rows))
        placed = []
        for y, name in ends:
            if placed and y - placed[-1] < gap:
                y = placed[-1] + gap
            placed.append(y)
            ax.annotate(name, (len(rows[0][key]) - 1, y), xytext=(8, 0),
                        textcoords='offset points', va='center', fontsize=8, color=INK)
        ax.set_title(title, loc='left', color=INK, fontsize=11)
        ax.set_xlabel('Epoch', color=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
        ax.margins(x=0.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc='upper center',
               ncol=len(rows), labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(f'{OUT}/{group}_sweep.png', dpi=150)
    plt.close(fig)


def main():
    results = json.load(open(f'{OUT}/results.json'))
    md = ['# HW6 MLP results\n', 'Test accuracy is measured after the final epoch (as main.py does). '
          '"Best" is the highest test accuracy seen at any epoch.\n']
    groups = [('default', 'Default parameters'), ('batch', 'Batch-size sweep'),
              ('lr', 'Learning-rate sweep (best batch size)')]
    groups += [(g, f'Learning-rate sweep (batch {g[len("lr_batch"):]})')
               for g in results if g.startswith('lr_batch')]
    for group, title in groups:
        if group not in results:
            continue
        rows = list(results[group].values())
        md += [f'## {title}\n', table(rows), '']
        if group != 'default':
            plot(group, rows)
            md += [f'![{title}]({group}_sweep.png)\n']
        else:
            r = rows[0]
            md += ['Per-epoch: ' + ', '.join(
                f'e{i}: loss {l:.3f} / train {a:.1f}% / test {t:.1f}%'
                for i, (l, a, t) in enumerate(zip(r['train_loss'], r['train_acc'], r['test_acc']))), '']
    open(f'{OUT}/summary.md', 'w').write('\n'.join(md))
    print(f'Wrote {OUT}/summary.md')


if __name__ == '__main__':
    main()
