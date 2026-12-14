"""Summarize experiment 002 without changing selection or training any model."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'/'ml_edge_v2'


def main():
    selection=json.loads((OUT/'locked_selection.json').read_text())
    champion=selection['champion']
    res=pd.read_csv(OUT/'results.csv')
    base=res[res.cost_multiplier==1]
    combined=base[base.period=='combined'].set_index('model')
    annual=base.pivot(index='model',columns='period',values='total_return_pct')
    stress=res[(res.period=='combined')&(res.cost_multiplier==2)].set_index('model')
    challeng=json.loads((OUT/'challenge_summary.json').read_text())
    issues=pd.read_csv(OUT/'data_issues.csv')
    gaps=pd.read_csv(OUT/'long_data_gaps.csv') if (OUT/'long_data_gaps.csv').exists() else pd.DataFrame()
    descriptor={
        'ridge':'Regularized linear baseline',
        'decision_tree':'Small interpretable nonlinear rules',
        'random_forest':'Averages bagged nonlinear trees',
        'extra_trees':'Averages randomized tree splits',
        'lightgbm':'Boosted trees with small leaf counts',
        'xgboost':'Regularized boosted trees',
        'ann':'Two hidden layers for tabular interactions',
        'cnn':'Local 24-bar patterns plus tabular context',
        'lstm':'Gated 24-bar sequence memory plus context',
        'gru':'Compact gated 24-bar sequence memory plus context',
        'hybrid':'Equal average: LightGBM + XGBoost + Random Forest + LSTM',
        'momentum':'Untuned 24-hour directional momentum',
        'reversal':'Untuned opposite of 24-hour momentum',
        'no_trade':'Cash/no-trade baseline',
    }
    lines=['# Forex ML research results — 4 November 2026','',
           f'**Highest-ranked research comparator in 2023–2024 validation: {champion}.**',
           ('Validation permitted further candidate consideration.' if selection['models'][champion]['score']>0 else
            '**No model passed the positive-validation gate. The approved research decision is no trade; the highest-ranked model is evaluated for diagnosis only.**'),
           'Later-year results were not used to replace this selection. All history has been available to the project before this experiment.',
           '', '## What ran',
           '20 model configurations: two each for Ridge, Decision Tree, Random Forest, Extra Trees, LightGBM, XGBoost, ANN, CNN, LSTM and GRU. Each configuration used two chronological validation folds and three trade thresholds. A fixed four-model hybrid added three threshold trials: 63 configurations/threshold combinations in total.',
           'Each of the ten selected family configurations was then refitted annually for 2025 and 2026. Total: 60 model training runs (40 validation and 20 annual evaluation); each tree wrapper may fit two target estimators. Seeds were fixed, not searched.',
           'No random time split, no future features, no tuning on 2025–2026, and no fabricated trades on missing labels.',
           '', '## Comparable later-year performance',
           '2025 is the full year; 2026 ends 30 October. Returns are cumulative, not annualized. Risk is fixed at 0.5% of initial capital per trade, max two positions per session. These are unconstrained signal-P&L sums before lot rounding and margin checks; they deliberately continue beyond challenge breach or bankruptcy thresholds for diagnosis. A real challenge account would stop earlier. Values below -100% are therefore not executable account returns.',
           '', '| Model | 2025 % | 2026 % | Combined % | Daily Sharpe | Realized daily DD % | Double-cost combined % |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for model,r in combined.iterrows():
        label=model+(' **preselected**' if model==champion else '')
        lines.append(f"| {label} | {annual.at[model,'2025']:.2f} | {annual.at[model,'2026']:.2f} | {r.total_return_pct:.2f} | {r.sharpe:.2f} | {r.realized_daily_dd_pct:.2f} | {stress.at[model,'total_return_pct']:.2f} |")
    c=combined.loc[champion]
    annual_ok=all(annual.loc[champion,['2025','2026']]>0)
    ci_ok=c.ci_low_daily_pct>0
    costs_ok=stress.at[champion,'total_return_pct']>0
    validation_ok=selection['models'][champion]['score']>0
    passes=annual_ok and ci_ok and costs_ok and validation_ok
    save_json = lambda name, obj: (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
    save_json('decision.json',dict(research_comparator=champion,approved_live_trading=False,
              validation_gate=bool(validation_ok),positive_both_later_years=bool(annual_ok),
              bootstrap_lower_positive=bool(ci_ok),double_cost_positive=bool(costs_ok),
              all_historical_screening_gates=bool(passes),
              prospective_validation=False,data_gaps=len(gaps)))
    lines+=['', '## Decision',
            ('The preselected candidate passes the historical screening gates; it still requires execution verification and new forward data.' if passes else
             'The preselected candidate does not pass all the research gates. This run has not established a deployable profitable strategy.'),
            f'- Positive returns in both later years: {annual_ok}.',
            f'- Positive mean-daily-return 95% block-bootstrap lower bound: {ci_ok}.',
            f'- Positive combined return under doubled costs: {costs_ok}.',
            f'- Positive worst-year validation Sharpe: {validation_ok}.',
            f'- Combined mean-daily-return interval: [{c.ci_low_daily_pct:.4f}%, {c.ci_high_daily_pct:.4f}%] at the modeled risk.',
            'These intervals do not correct the project’s prior strategy searches. Repeatedly choosing a later-year winner would invalidate the selection protocol.',
            '', '## Coverage sensitivity (no retuning)',
            'Sixteen pairs have a 758-hour gap between 28 September and 30 October 2026. The following diagnostic stops BEFORE that outage, on 28 September exclusive; it does not change model selection or parameters.',
            '', '| Model | Jan 2025–25 Sep 2026 return % | Trades |',
            '|---|---:|---:|']
    coverage_rows=[]
    for model in combined.index:
        path=OUT/f'trades_{model}.csv'
        try:tape=pd.read_csv(path,parse_dates=['entry_time'])
        except pd.errors.EmptyDataError:tape=pd.DataFrame()
        cut=tape[tape.entry_time < '2026-09-28'] if len(tape) else tape
        ret=float(cut.pnl_pct.sum()) if len(cut) else 0.
        coverage_rows.append(dict(model=model,return_pct=ret,trades=len(cut)))
        lines.append(f'| {model} | {ret:.2f} | {len(cut)} |')
    pd.DataFrame(coverage_rows).to_csv(OUT/'coverage_sensitivity.csv',index=False)
    lines += [
            '', '## Your $5,000 challenge',
            'Public two-step targets checked in this chat: $400 then $300 (8% / 6%), not 8% / 5%; daily loss allowance starts at $250, overall loss allowance $500. Three qualifying $50 days are required per phase. Public daily reset: 00:00 UTC. Your one-month preference is modeled as 30 calendar days per phase.',
            f"The preselected model returned a modeled ${c.total_return_pct*50:.2f} over the entire later-year period, not per month.",
            f"Historical overlapping sequential scenarios: {challeng['windows']}; phase-one outcomes {challeng['phase1_counts']}; both phases within their 30-day windows: {challeng['both_pass']}.",
            'These are approximate scenario counts, not independent success probabilities. Exact entry-balance per-trade limits, lot rounding, margin and broker bid/ask replay remain unverified. Realized daily drawdown understates possible intraday floating drawdown. No account was opened or traded.',
            '', '## Data quality and limitations',
            f'{len(issues)} opportunities have logged data issues: {issues.issue.value_counts().to_dict()}. Future-label omissions mean results are provisional. See data_issues.csv for exact pair/time.',
            f'{len(gaps)} long source-data gaps are separately listed in long_data_gaps.csv; session_coverage.csv measures available scheduled entries. Missing sessions do not appear among labeled opportunities.',
            'Hourly spreads are proxies, not executable bid/ask quotes. H1 bars cannot reveal intrabar sequencing, so simultaneous bracket touches resolve to stop. USD conversion at hourly boundaries is approximate. All trades end intraday.',
            'The sequence networks are deliberately compact. Adding Transformers or more hybrids without evidence from these comparisons would expand the search rather than demonstrate an edge.',
            '', '## Model roles and chosen settings',
            '| Family | Purpose | Selected variant | Predicted net-R threshold | Worst validation-year Sharpe |',
            '|---|---|---:|---:|---:|']
    for model,setting in selection['models'].items():
        lines.append(f"| {model} | {descriptor[model]} | {setting['variant']} | {setting['threshold']} | {setting['score']:.3f} |")
    if (OUT/'m15_replay_summary.json').exists():
        replay=json.loads((OUT/'m15_replay_summary.json').read_text())
        h1=sum(r['h1_return_pct'] for r in replay['annual'])
        m15=sum(r['m15_return_pct'] for r in replay['annual'])
        lines+=['', '## Finer execution sensitivity',
                f"Replayed {replay['replayed_trades']} of {replay['selected_trades']} preselected-model trades with M15 bars, keeping signals and parameters fixed. On that same matched subset, H1 returned {h1:.2f}% and M15 returned {m15:.2f}%. The finer replay does not reverse the loss conclusion.",
                f"Unresolved M15 issues: {replay['issues']}.",
                'This is a bar-resolution sensitivity check, not tick execution or a repair of the month-long source-data gap.']
    lines+=['', 'Variant settings are defined in ml_edge_research.py. Full tuning trials, predictions, trade tapes, daily returns, fitted models and input hashes are saved alongside this report.',
            '', '## Reproduction',
            'Run with python: test_ml_edge_research.py, ml_edge_research.py, then ml_research_report.py. Existing predictions are cached for resuming this exact experiment; a changed experiment needs a new output directory.',
            '', '## Sources',
            '- https://fundedhive.com/blog/1-step-vs-2-step-prop-firm-challenge-which-one-fits',
            '- https://fundedhive.com/pay_from_profits',
            '- https://scikit-learn.org/stable/common_pitfalls',
            '- https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf']
    (OUT/'research_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plt.style.use('seaborn-v0_8-whitegrid')
    fig,axes=plt.subplots(2,1,figsize=(12,9),layout='constrained')
    for model in dict.fromkeys([champion,'hybrid','ann','ridge']):
        d=pd.read_csv(OUT/f'daily_{model}.csv',parse_dates=['date']).set_index('date').net_r
        axes[0].plot(d.index,25*d.cumsum(),label=model+(' (preselected)' if model==champion else ''),linewidth=1.5)
    axes[0].axhline(0,color='black',linewidth=.8)
    axes[0].set(title='Signal replay at fixed $25 risk — continued beyond challenge breaches',ylabel='Hypothetical cumulative P&L ($)')
    axes[0].legend(loc='best')
    base_plot=combined.loc[[m for m in combined.index if m in selection['models']]]
    colors=['#1e6ca5' if m==champion else '#9aa6ae' for m in base_plot.index]
    axes[1].bar(base_plot.index,base_plot.total_return_pct,color=colors)
    axes[1].axhline(0,color='black',linewidth=.8)
    axes[1].tick_params(axis='x',rotation=30)
    axes[1].set(title='Combined January 2025–October 2026 return after modeled costs',ylabel='Cumulative return (%)')
    fig.suptitle('Research results — not live performance or a verified challenge simulation',fontsize=13)
    fig.savefig(OUT/'model_comparison.png',dpi=150);plt.close(fig)
    print((OUT/'research_results.md').read_text())


if __name__=='__main__':main()
