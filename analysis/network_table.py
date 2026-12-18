"""Build tables/network.tex and print summary numbers from data/derived/network_sensitivity.csv."""
import pandas as pd
R = pd.read_csv('data/derived/network_sensitivity.csv')
CLS = {'azure2024_chat': 'chat', 'burstgpt': 'chat', 'azure2024_code': 'code', 'copilot2026': 'agent',
       'tracelab_claude': 'agent', 'tracelab_codex': 'agent'}
R['cls'] = R.trace.map(CLS)
R['df_vs_cloud'] = 100 * ((1 - R.save_vs_cloud / 100) / (1 - R.save_vs_devfirst / 100) - 1)  # device-first energy relative to cloud-only (%)
SC = [('No network energy', 'any', -1, 'power_model_0'),
      ('0.06\\,kWh/GB, whole response', 'llama.cpp', 0, 'fixed_0.06'),
      ('0.06\\,kWh/GB, streamed', 'llama.cpp', 1, 'fixed_0.06'),
      ('0.14\\,kWh/GB, whole response', 'llama.cpp', 0, 'mobile_0.14'),
      ('0.14\\,kWh/GB, streamed', 'llama.cpp', 1, 'mobile_0.14')]
lines = ['\\begin{tabular}{@{}lrrrrr@{}}', '\\toprule',
         'Network scenario & Chat & Code & Agent & vs cloud & Net share \\\\', '\\midrule']
for lab, rt, s, i in SC:
    g = R[(R.runtime == rt) & (R.stream == s) & (R.intensity == i)]
    cells = []
    for c in ('chat', 'code', 'agent'):
        h = g[g.cls == c].save_vs_devfirst
        cells.append(f'{h.min():.0f}--{h.max():.0f}')
    lines.append(f'{lab} & ' + ' & '.join(cells) + f' & {g.save_vs_cloud.max():.1f} & {g.net_share_of_cloud.max():.0f} \\\\')
    print(lab, cells, 'save_vs_cloud_max', round(g.save_vs_cloud.max(), 1), 'net_share', round(g.net_share_of_cloud.min(), 1), round(g.net_share_of_cloud.max(), 1),
          'devfirst_vs_cloud_min', round(g.df_vs_cloud.min(), 1), g.loc[g.df_vs_cloud.idxmin(), ['trace', 'cloud']].tolist())
lines += ['\\bottomrule', '\\end{tabular}']
open('paper/tables/network.tex' if False else 'data/derived/network_table.tex', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
neg = R[R.df_vs_cloud < 0]
print('cells where device-first < cloud-only:', len(neg)); print(neg[['runtime', 'stream', 'intensity', 'cloud', 'trace', 'df_vs_cloud']].round(1).to_string())
