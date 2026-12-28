"""Write the table panels and numerical inputs for Figure 1."""
import csv
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from build_paper_tables import ORDER, TABULAR, SEQUENTIAL, gt_records, load

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT))
from posttrain.llm_lane.text_data import ALPACA_SOURCE_RECORDS, TRAIN_RECORDS
from posttrain.tabpfn_lane.common import build_split
from tools.consumers import transfer_summary
from tools.dataset_io import load_dataset
from tools.select_runs import select
from tools.summarize_runs import call_rng, cell_values, paired, read_rows
from tools.tep_balanced_accuracy_summary import balanced_from_counts

RAW = PAPER / 'results_raw'
RUNS = ROOT / 'results/extended_experiments/runs'
OUT = ROOT / 'results_and_logs/paper'
METHODS = [method for method in ORDER if method not in ('prior_only', 'structural_only')]
MULTI = [method for method in METHODS if method != 'deleteall']
SIDES = ['baseline', 'data_only', 'model_only', 'joint']


def save(name, columns, rows):
    with (OUT / f'{name}.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    print(name, len(rows), 'rows')


def runs(group, pattern='*/f2/raw.csv'):
    files = sorted((RUNS / group).glob(pattern))
    frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    return frame[frame.status.isin(['ok', 'degenerate'])]


def fixed(frame):
    return frame[frame.seed.eq(frame.dataset.isin(['adult', 'flights']).astype(int))]


def scores(frame, method, datasets=TABULAR, metric='test_acc'):
    means = frame[frame.method.eq(method)].groupby(['dataset', 'seed'])[metric].mean()
    return means.groupby('dataset').mean().loc[list(datasets)].tolist()


def panel(values):
    return [*values, np.mean(values)]


def comparison(main):
    inputs = RAW / 'comparison'
    certified = pd.read_csv(inputs / 'cert_tabular.csv')
    certified['test_acc'] = certified.test_acc_exact
    variants = {'carveprep_within_b': runs('e3'), 'carveprep_er': runs('e16icl'), 'carveprep_cert': certified}
    sensors = []
    for method, block in [(None, runs('e8', '*/raw.csv')),
                          ('carveprep_within_b', pd.read_csv(inputs / 'within_b_tep.csv')),
                          ('carveprep_er', pd.read_csv(inputs / 'er_tep.csv'))]:
        if method:
            block['method'] = method
            block['dataset'] = block.dataset.replace({'tep/fault01': 'tep'})
        block['balanced_acc'] = block.apply(balanced_from_counts, axis=1)
        sensors.append(block[['dataset', 'method', 'seed', 'train_seed', 'balanced_acc']])
    sensors = pd.concat(sensors, ignore_index=True)
    sensor_columns = ['F01', 'F04', 'F05', 'F07', 'F12', 'F14', 'tep_mean']
    rows = []
    for method in [*MULTI[:-1], *variants, 'clean']:
        tabular = panel(scores(variants[method], 'carveprep') if method in variants else scores(main, method))
        sequential = panel(scores(sensors, method, SEQUENTIAL, 'balanced_acc'))
        rows.append([method, *tabular, *sequential])
    save('table01', ['method', *TABULAR, 'tabular_mean', *sensor_columns], rows)

    pools = fixed(runs('e4'))
    rows = []
    for key in ['jellyfish', 'e4_baselines_only', 'e4_baselines_grid', 'e4_existing_only', 'carveprep', 'e4_union']:
        subset = pools[pools.tag.eq(key)] if key.startswith('e4') else fixed(main[main.method.eq(key)])
        selected = subset.chosen_policy.str.startswith('carveprep@', na=False)
        rows.append([key, subset.test_acc.mean(), subset[selected].dataset.nunique()])
    save('table03', ['pool', 'accuracy', 'allocation_count'], rows)


def selected_tables(main, selected, arms):
    rows = []
    grid = selected.set_index(['method', 'dataset'])
    metrics = ['test_acc', 'test_acc_min', 'test_acc_max']
    for method in METHODS:
        block = grid.loc[method].loc[list(TABULAR)]
        rows.append([method, *block[metrics].values.flatten(), block.test_acc.mean(), block.test_acc_mean.mean()])
    save('table04', ['method', *[f'{dataset}_{metric}' for dataset in TABULAR for metric in metrics],
                     'selected_mean', 'all_mean'], rows)

    rows = []
    for method in ORDER:
        block = grid.loc[method]
        times = main[main.method.eq(method)]
        rows.append([method, block.n_acted.mean(), block.cells_changed.mean(), gt_records(method, 'adult'),
                     times.wall_seconds.mean(), times.probe_runs.mean()])
    save('table09', ['method', 'acted', 'changed', 'ground_truth', 'seconds', 'short_runs'], rows)

    cells, _ = load(RAW / 'main_comparison', OUT / 'f2_merged.csv')
    certified = pd.concat([pd.read_csv(path) for path in sorted((RAW / 'runs/e13abs').glob('*_cert/f2/raw.csv'))])
    cert_tab = select(certified, ['dataset']).set_index('dataset').test_acc
    cert_tab.to_csv(OUT / 'certified_tabular.csv')
    cert_tep = pd.read_csv(OUT / 'certified_tep.csv').set_index('dataset').test_acc
    rows = []
    for method in [*METHODS[:-1], 'carveprep_cert', 'clean', *SIDES]:
        if method in SIDES:
            tabular = arms[arms.family.eq('main')].set_index('dataset').loc[list(TABULAR), method].tolist()
            sequential = arms[arms.family.eq('tep')].sort_values('dataset')[method].tolist()
        elif method == 'carveprep_cert':
            tabular = cert_tab.loc[list(TABULAR)].tolist()
            sequential = cert_tep.loc[list(SEQUENTIAL)].tolist()
        else:
            tabular = [grid.loc[(method, dataset), 'test_acc'] for dataset in TABULAR]
            sequential = [float(cells[dataset, method]['test_acc']) for dataset in SEQUENTIAL]
        rows.append([method, *panel(tabular), *panel(sequential)])
    save('table10', ['method', *TABULAR, 'tabular_mean', *SEQUENTIAL, 'tep_mean'], rows)


def dataset_tables():
    adult = build_split(load_dataset('adult', max_rows=2000, seed=1), 1, 500).train_df.reset_index(drop=True)
    actions = pd.read_csv(RAW / 'runs/e6/adult_carveprep/f2/artifacts/adult/rho0.4/seed1/carveprep/records.csv').action
    assert len(adult) == len(actions)
    rows = []
    for attr, names in [('gender', ['Female', 'Male']), ('race', ['White', 'Black', 'All other races'])]:
        for name in names:
            mask = adult[attr].eq(name) if name != 'All other races' else ~adult[attr].isin(names[:2])
            rows.append([name, mask.sum(), 100 * mask.mean(), 100 * actions[mask].eq(3).mean(),
                         100 * actions[mask].eq(2).mean(), 100 * mask[actions.ne(3)].mean()])
    save('table05', ['group', 'count', 'share', 'delete', 'repair', 'kept_share'], rows)
    rows = []
    for dataset in (*TABULAR, 'tep'):
        blob = load_dataset(dataset, max_rows=2000, seed=0)
        if dataset == 'tax':
            description = (ROOT / 'data/tax10k/rules.txt').read_text()
            size = int(re.search(r'(\d+)k Tax source', description)[1]) * 1000
        elif dataset == 'tep':
            size = len(blob.dirty)
        else:
            with (ROOT / 'data' / dataset / 'clean_index.csv').open() as handle:
                size = sum(1 for row in csv.reader(handle)) - 1
        pool = f'{len(blob.dirty):,} (1.25k–10k)' if dataset in ('adult', 'tax') else len(blob.dirty)
        rows.append([dataset, size, pool, len(blob.feature_columns), len(blob.fds),
                     blob.dirty[blob.label_column].nunique(), 'Sequential' if blob.is_timeseries else 'Tabular',
                     'TabPFN-v2'])
    rows.append(['alpaca', ALPACA_SOURCE_RECORDS, TRAIN_RECORDS, None, None, None, 'Text',
                 'Qwen2.5-1.5B-Instruct (LoRA)'])
    save('table08', ['dataset', 'size', 'pool', 'features', 'dependencies', 'classes', 'kind', 'downstream_model'], rows)


def scale_table(selected, arms):
    scale = pd.read_csv(OUT / 'scale.csv')
    methods = ['nofix', 'raha_baran', 'jellyfish', 'carveprep', 'clean']
    rows = []
    for record in arms[arms.dataset.isin(['adult', 'tax10k'])].sort_values(['dataset', 'pool']).itertuples():
        source = selected if record.family == 'main' else scale[scale.pool.eq(record.pool)]
        block = source[source.dataset.eq(record.dataset)].set_index('method')
        rows.append([record.dataset, record.pool, *block.loc[methods, 'test_acc'],
                     *[getattr(record, side) for side in SIDES], 100 * record.interaction])
    save('table06', ['dataset', 'pool', *methods, *SIDES, 'interaction_pp'], rows)


def controls(main):
    reference = runs('e2')
    tags = ['e2n25', 'e2n50', 'e2n100', 'e2n200', 'e2nfull']
    methods = ['ref_only', 'nofix_plus_ref', 'carveprep_plus_ref']
    pairs = reference[reference.method.eq('ref_only')].drop_duplicates(['tag', 'dataset', 'seed'])
    rows = [['pairs', *pairs.groupby('tag').size().loc[tags]]]
    full = []
    for method in methods:
        subset = reference[reference.method.eq(method)]
        rows.append([method, *subset.groupby(['tag', 'dataset']).test_acc.mean().groupby('tag').mean().loc[tags]])
        full.append([method, *panel(scores(subset[subset.tag.eq(tags[-1])], method))])
    save('table11_sizes', ['method', *tags], rows)
    save('table11_full', ['method', *TABULAR, 'mean'], full + [['clean', *panel(scores(main, 'clean'))]])
    menus = pd.read_csv(OUT / 'e1_menus.csv')
    menus['tag'] = pd.Categorical(menus.tag, ['full', 'delete_only', 'no_downweight', 'no_repair', 'full_lar'])
    rows = []
    for record in menus.sort_values(['error_type', 'rho', 'tag']).itertuples():
        rows.append([f'{record.error_type}_{record.rho}_{record.tag}', record.test_acc,
                     None if record.tag == 'full' else 100 * record.delta_vs_full, 100 * record.share_delete,
                     100 * record.share_repair, 100 * record.share_downweight, record.tables_repair,
                     record.tables_downweight, record.tables_nofix, record.nofix, record.clean])
    save('table12', ['menu', 'accuracy', 'delta_pp', 'delete', 'repair', 'downweight', 'repair_tables',
                     'downweight_tables', 'noop_tables', 'nofix', 'clean'], rows)
    errors, trials = runs('e5a'), runs('e5b')
    rows = []
    for tag in ['e5a', 'e5afeat', 'e5apair', 'e5b_nolabel', 'e5b_nofdtypo']:
        subset = errors[errors.tag.eq(tag)] if tag.startswith('e5a') else fixed(main)
        means = subset.groupby('method').test_acc.mean()
        best = means.loc[METHODS[5:-2]].idxmax()
        score = means.carveprep if tag.startswith('e5a') else trials[trials.tag.eq(tag)].test_acc.mean()
        rows.append([f'{tag}_{best}', means.nofix, means[best], score, means.clean])
    save('table13', ['setting_baseline', 'nofix', 'best', 'carveprep', 'clean'], rows)
    rows = []
    for method in ['nofix', 'rho_loss', 'influence', 'raha_baran', 'jellyfish', 'e7a', 'e16icl', 'carveprep']:
        subset = runs(method) if method in ('e7a', 'e16icl') else main[main.method.eq(method)]
        external = sum(main[main.method.eq(arm)].wall_seconds.mean() for arm in ('raha_baran', 'jellyfish'))
        probes = subset.probe_runs
        rows.append([method, subset.wall_seconds.mean(), external if method == 'e16icl' else None,
                     probes.min(), probes.max() if probes.max() != probes.min() else None, subset.test_acc.mean()])
    save('table14', ['method', 'seconds', 'external_seconds', 'short_min', 'short_max', 'accuracy'], rows)


def extensions():
    alpaca = pd.read_csv(RAW / 'alpaca.csv')
    losses = alpaca.groupby('method')[['test_nll', 'n_repaired', 'n_deleted', 'n_downweighted']].mean()
    losses['loss_minus_carveprep'] = losses.test_nll - losses.loc['carveprep', 'test_nll']
    losses.to_csv(OUT / 'alpaca.csv')
    records, _, _ = transfer_summary.load(RUNS / 'e9a_e6/e9a_raw.csv')
    frame = pd.DataFrame(records).query("status != 'failed'")
    cols = ['test_acc', 'balanced_acc']
    frame[cols] = frame[cols].astype(float)
    means = frame.groupby(['consumer', 'method', 'dataset'])[cols].mean().groupby(['consumer', 'method']).mean()
    rows = []
    for consumer in transfer_summary.CONSUMER_ORDER:
        scores_by_method = means.loc[consumer].drop('clean', errors='ignore')
        baseline, prep = scores_by_method.test_acc.loc[['nofix', 'carveprep']]
        ranks = scores_by_method.rank(ascending=False, method='first').loc['carveprep']
        rows.append([baseline, prep, 100 * (prep - baseline), *ranks])
    labels = ['nofix', 'carveprep', 'gain_pp', 'rank', 'balanced_rank']
    save('table15', ['metric', *transfer_summary.CONSUMER_ORDER], [[label, *values] for label, values in zip(labels, zip(*rows))])
    placements = runs('e15', '*/e15/raw.csv')
    rows = []
    for policy in (8449, 91):
        for seed, block in placements.groupby('train_seed'):
            subset = block[block.method.eq(f'gt_placement_{policy}')]
            assert len(subset) == 32
            mixed = block[block.method.eq(f'mixed_{policy}')].test_acc.item()
            rows.append([f'{policy}_{seed}', subset.m_cells.iloc[0], subset.test_acc.min(), subset.test_acc.mean(),
                         subset.test_acc.max(), mixed])
    save('table16', ['policy_seed', 'gt_cells', 'min', 'mean', 'max', 'mixed'], rows)
    rows = []
    metrics = ['test_nll', 'n_repaired', 'n_deleted', 'n_downweighted']
    for pool, methods in [('repro', ['carveprep_delonly', 'carveprep']), ('value_s*', ['carveprep_value'])]:
        block = runs('e10', f'e10_text_{pool}/raw.csv').groupby('method')[metrics].mean()
        rows.extend([[method, *block.loc[method]] for method in ['nofix', 'ref_loss_delete', *methods]])
    save('table17', ['method', *metrics], rows)


def held_out():
    frame = runs('e1f')
    save('table18', ['method', *TABULAR, 'mean'], [[method, *panel(scores(frame, method))] for method in MULTI])
    values = cell_values(read_rows(str(RUNS), {'ms'}, ['e1f']), 'test_acc')
    rows = []
    for method in ['nofix', 'jellyfish', 'rho_loss', 'influence', 'raha_baran']:
        rng = call_rng(0, 'e1f', 'test_acc', 'mean3', 'carveprep', method)
        result = paired(values, 'carveprep', method, 'mean3', 10000, rng)
        rows.append([method, *[100 * result['tables'][dataset]['mean'] for dataset in TABULAR],
                     *[100 * result[key] for key in ('mean', 'lo', 'hi')]])
    save('table18_gains', ['baseline', *TABULAR, 'mean', 'lower', 'upper'], rows)


def motivation(arms):
    surface = RAW / 'motivation'
    states = pd.read_csv(surface / 'states.csv')
    trained = pd.concat([pd.read_csv(path) for path in sorted(surface.glob('ideal_shard_*.csv'))])
    space = states.merge(trained, on=['candidate_id', 'strategy_hash'], how='left', validate='one_to_one')
    if not space.selected.eq(space.ideal_test_acc.notna()).all():
        raise ValueError('Grid membership and measured policy IDs differ')
    space[['candidate_id', 'kappa', 'eta', 'selected', 'ideal_test_acc', 'checkpoint_acc']].to_csv(
        OUT / 'figure01_space.csv', index=False)
    indexed = space.set_index('candidate_id')
    grid = indexed.ideal_test_acc
    save('surface_interactions', ['weight', 'gain_weight_pp', 'gain_joint_pp', 'interaction_pp'],
         [[indexed.loc[weighted, 'beta'], 100 * (grid[weighted] - grid[0]),
           100 * (grid[joint] - grid[0]), 100 * (grid[joint] - grid[weighted] - grid[1] + grid[0])]
          for weighted, joint in [(3, 11), (67, 75), (83, 91), (99, 107)]])

    controls = RAW / 'controls'
    uniform = pd.read_csv(controls / 'uniform.csv').query('model_seed == 0').set_index('candidate_id')
    mixed = pd.read_csv(controls / 'mixed.csv').query("model_seed == 0 and family == 'mixed'").set_index('target_candidate_id')
    policies = []
    for name, record in [('nofix', uniform.loc[0]), ('deleteall', uniform.loc[2]),
                         ('downweightall', uniform.loc[3]), ('mixed_8449', mixed.loc[8449])]:
        policies.append([name, record.kappa, record.eta, int(record.n_kept), 100 * record.test_correct / record.test_rows])
    comparisons = []
    for policy in (8449, 91):
        placements = pd.read_csv(controls / f'placements_{policy}.csv')
        selected = placements.sort_values(['test_acc', 'subset_seed']).iloc[0]
        comparisons.append([policy, mixed.loc[policy, 'test_acc'], selected.subset_seed, selected.oracle_cell_writes,
                            placements.test_acc.min(), placements.test_acc.mean(), placements.test_acc.max()])
        if policy == 8449:
            policies.append(['gt_placement_8449', selected.kappa, selected.eta, int(uniform.loc[0, 'n_kept']),
                             100 * selected.test_correct / selected.test_rows])
    save('figure01_policies', ['method', 'kappa', 'eta', 'n_kept', 'accuracy_pct'], policies)
    save('placement_comparisons', ['policy', 'mixed_acc', 'subset_seed', 'edits', 'gt_min', 'gt_mean', 'gt_max'], comparisons)
    beers = arms[arms.dataset.eq('beers')].iloc[0]
    save('figure01_beers', ['arm', 'accuracy_pct', 'gain_pp'],
         [[side, 100 * beers[side], 100 * (beers[side] - beers.baseline)] for side in SIDES]
         + [['interaction', None, 100 * beers.interaction]])


if __name__ == '__main__':
    inputs = [RAW, RUNS, RUNS.parent / 'placement_inputs']
    save('run_files', ['group', 'file'],
         [[path.relative_to(folder).parts[0], path.relative_to(ROOT)] for folder in inputs
          for path in sorted(folder.rglob('*')) if path.is_file() and path.suffix in {'.csv', '.json', '.npz'}])
    main = runs('e1')
    selected = pd.read_csv(OUT / 'f2_merged.csv')
    arms = pd.read_csv(OUT / 'fourarm.csv')
    comparison(main)
    selected_tables(main, selected, arms)
    dataset_tables()
    scale_table(selected, arms)
    controls(main)
    extensions()
    held_out()
    motivation(arms)
    for number in ('02', '07'):
        metadata = pd.read_csv(PAPER / f'metadata/table{number}.csv')
        metadata.to_csv(OUT / f'table{number}.csv', index=False)
