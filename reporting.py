"""Publication figures and auditable routing diagnostics (no inference)."""
import statistics as st
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from phase2_common import save, figure, finish, table_figure, finish_table


def clean_table(charts, name, cells, labels, title, subtitle):
    fig, ax = table_figure(charts, name, title, subtitle, len(cells))
    ax.axis('off')
    tab = ax.table(cellText=cells, colLabels=labels, cellLoc='center', bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(12)
    tab.auto_set_column_width(list(range(len(labels))))
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#19364a' if row == 0 else '#edf3f7' if row % 2 else '#ffffff')
        if row == 0:
            cell.set_text_props(color='white', weight='bold')
    finish_table(fig, charts, name)


def report(output, charts, tasks, weak, strong, ratings, cascade, rows, categories, aliases):
    cats = sorted({t['category'] for t in tasks})
    subtitle = f'n={len(tasks)} paired tasks · 95% task-bootstrap CI · dollar prices illustrative'
    collapse = '; '.join(f'{name}: thresholds {", ".join(map(str, values))}' for name, values in aliases.items())
    print('Self-router collapse: ' + collapse)
    headline = [r for r in rows if not r['strategy'].startswith('random@')]
    save(output, 'headline', headline)
    def label(name):
        if name == 'oracle':
            return 'oracle (upper bound)'
        if name in aliases and len(aliases[name]) > 1:
            ts = aliases[name]
            return f'self > {ts[0]}–{ts[-1]}'
        return name
    clean_table(charts, 'headline', [[label(r['strategy']),
        f"{r['quality']:.1%} [{r['ci_low']:.1%}, {r['ci_high']:.1%}]",
        f"{r['strong_call_pct']:.1f}", f"{r['seconds']:.2f}", f"{r['tokens']:.1f}",
        f"{r['usd_per_1k_tasks']:.4f}", 'N/A' if r['PGR'] is None else f"{r['PGR']:.2f}"] for r in headline],
        ['Strategy', 'Pass rate [95% CI]', 'Strong calls %', 'Sec/task', 'Tokens/task',
         '$/1k tasks\n(illustrative)', 'PGR'], 'Router quality and cost', subtitle + '\nSelf rows group thresholds with identical routing; oracle uses known outcomes.')
    for metric, xlabel in [('seconds', 'Seconds/task'), ('tokens', 'Tokens/task'),
                           ('usd_per_1k_tasks', 'USD/1k tasks (illustrative)')]:
        with plt.rc_context({'font.size': 12, 'axes.titlesize': 12,
                             'axes.labelsize': 12, 'xtick.labelsize': 12,
                             'ytick.labelsize': 12, 'legend.fontsize': 12}):
            fig, ax = plt.subplots(figsize=(12, 7), dpi=150)
            fig.suptitle('Routing cost versus quality', fontsize=20)
            ax.set_title(subtitle, fontsize=12, pad=15)
            baselines = {r['strategy']: r for r in rows}
            endpoints = [baselines[s] for s in ('always-cheap', 'always-strong')]
            ax.plot([r[metric] for r in endpoints], [r['quality'] for r in endpoints],
                    '--', color='#888888', linewidth=1, label='linear mix', zorder=1)
            main = {'always-cheap', 'always-strong', 'heuristic', 'self>3',
                    'self>5', 'cascade', 'oracle'}
            offsets = {'always-cheap': (8, -5), 'always-strong': (8, 6),
                       'heuristic': (8, 9), 'self>3': (8, -16),
                       'self>5': (8, -18), 'cascade': (-8, 9), 'oracle': (8, 8)}
            if metric == 'usd_per_1k_tasks':
                offsets['heuristic'] = (8, 9)
                offsets['self>5'] = (-8, -18)
            random_label = True
            for r in sorted(rows, key=lambda r: not r['strategy'].startswith('random@')):
                name = r['strategy']
                is_random = name.startswith('random@')
                if not is_random and name not in main:
                    continue
                color = '#999999' if is_random else '#d58a14' if name == 'oracle' else '#176b93'
                ax.errorbar(r[metric], r['quality'],
                            yerr=[[max(0, r['quality']-r['ci_low'])],
                                  [max(0, r['ci_high']-r['quality'])]],
                            fmt='x' if is_random else '*' if name == 'oracle' else 'o',
                            markersize=5 if is_random else 13 if name == 'oracle' else 7,
                            color=color, capsize=3, elinewidth=.8 if is_random else 1.2,
                            alpha=.65 if is_random else 1, zorder=2 if is_random else 3,
                            label='random routing' if is_random and random_label else None)
                if is_random:
                    random_label = False
                    continue
                dx, dy = offsets[name]
                ax.annotate(label(name), (r[metric], r['quality']), xytext=(dx, dy),
                            textcoords='offset points', fontsize=12,
                            ha='left' if dx > 0 else 'right', va='center', color=color)
            ax.set(xlabel=xlabel, ylabel='Pass rate', ylim=(-.03, 1.05))
            ax.margins(x=.18)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.15)
            ax.legend(loc='lower right', frameon=False)
            fig.tight_layout(rect=(0, 0, 1, .95))
            fig.savefig(charts / f'{metric}.png', dpi=150)
            plt.close(fig)
    routing = [r for r in categories if r['strategy'] in ['heuristic','cascade',*aliases]]
    save(output, 'strong-calls-by-category', routing)
    for metric, name, title in [('strong_call_pct','strong-calls-by-category','Strong calls by category'), ('quality','categories','Pass rate by category')]:
        fig, ax = figure(charts,name,title,subtitle)
        names = ['heuristic','cascade',*aliases] if metric=='strong_call_pct' else [r['strategy'] for r in headline]
        width = .8/len(cats)
        for j, cat in enumerate(cats):
            vals=[next(r for r in categories if r['strategy']==s and r['category']==cat) for s in names]
            ax.bar([i-.4+width*(j+.5) for i in range(len(names))], [r[metric] for r in vals],width,label=cat,
                   yerr=None if metric=='strong_call_pct' else [[max(0,r['quality']-r['ci_low']) for r in vals],[max(0,r['ci_high']-r['quality']) for r in vals]],capsize=3)
        ax.set_xticks(range(len(names)),[label(s) for s in names],rotation=15)
        ax.set_ylabel('Strong calls (%)' if metric=='strong_call_pct' else 'Pass rate')
        ax.legend(); finish(fig,charts,name)
    histogram=[]
    for cat in cats:
        for needed in (False,True):
            ix=[i for i,t in enumerate(tasks) if t['category']==cat and (not weak[i]['pass'] and bool(strong[i]['pass']))==needed]
            for rating in [*range(1,11),None]:
                histogram.append(dict(category=cat,strong_needed=needed,rating=rating,count=sum(ratings[i]==rating for i in ix),group_n=len(ix)))
    save(output,'self-ratings',histogram)
    fig, axes=plt.subplots(len(cats),2,figsize=(16,9),squeeze=False)
    for j,cat in enumerate(cats):
        for k,needed in enumerate((False,True)):
            vals=[r for r in histogram if r['category']==cat and r['strong_needed']==needed]
            ax=axes[j,k]
            ax.bar(range(1,12),[r['count'] for r in vals],color='#176b93' if needed else '#8aa6b5')
            ax.set_xticks(range(1,12),[*map(str,range(1,11)),'invalid'])
            ax.set_title(f'{cat} · strong-needed: {needed} · n={vals[0]["group_n"]}')
            ax.set_ylabel('Tasks')
    fig.suptitle('Cheap-model self-ratings\nStrong-needed = cheap failed and strong passed (oracle outcomes)',fontsize=17)
    finish(fig,charts,'self-ratings')
    escalation=[]
    for cat in cats:
        ix=[i for i,t in enumerate(tasks) if t['category']==cat]
        esc=[i for i in ix if cascade[i]]
        missed=[i for i in ix if not cascade[i] and not weak[i]['pass']]
        escalation.append(dict(category=cat,n=len(ix),escalated_count=len(esc),escalated_pct=100*len(esc)/len(ix),
            escalated_strong_solved=sum(bool(strong[i]['pass']) for i in esc),non_escalated_count=len(ix)-len(esc),
            missed_escalations=len(missed),missed_rescuable_by_strong=sum(bool(strong[i]['pass']) for i in missed)))
    save(output,'escalation-analysis',escalation)
    clean_table(charts,'escalation-analysis',[[r['category'],r['n'],f"{r['escalated_pct']:.1f}%",f"{r['escalated_strong_solved']} / {r['escalated_count']}",r['missed_escalations'],r['missed_rescuable_by_strong']] for r in escalation],
        ['Category','Tasks','Escalated %','Strong solved / escalated','Missed escalations','Missed, strong could solve'],
        'Cascade escalation analysis','Missed = non-escalated cheap answer failed. Math gate uses three sampled answers, not the greedy answer.')
    for r in headline:
        print(f"{label(r['strategy'])}: pass {r['quality']:.1%} [{r['ci_low']:.1%}, {r['ci_high']:.1%}], strong {r['strong_call_pct']:.1f}%, {r['seconds']:.2f} sec/task, {r['tokens']:.1f} tokens/task, ${r['usd_per_1k_tasks']:.4f}/1k tasks")
    print('Cascade escalation analysis:', escalation)
