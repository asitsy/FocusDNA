import pandas as pd

from src.focus_config import REPORTS_DIR
from src.engine.diagnostics import describe_cluster_names, best_ablation_rows


def test_cluster_names_from_current_profiles():
    profiles = pd.read_csv(REPORTS_DIR / 'cluster_profiles.csv', index_col='cluster')
    names = describe_cluster_names(profiles)
    assert set(names) == set(profiles.index)
    assert names[int(profiles['daily_social_media_time'].idxmax())] == 'Social Media-Heavy Users'
    assert len(set(names.values())) == 4


def test_cluster_names_survive_label_permutation():
    profiles = pd.read_csv(REPORTS_DIR / 'cluster_profiles.csv', index_col='cluster')
    original = describe_cluster_names(profiles)
    renamed = profiles.rename(index=lambda i: i + 10)
    assert describe_cluster_names(renamed) == {i + 10: label for i, label in original.items()}


def test_cluster_names_fallback():
    profiles = pd.DataFrame({'unrelated': [1, 2]}, index=[4, 8])
    assert describe_cluster_names(profiles) == {4: 'Digital profile 4', 8: 'Digital profile 8'}


def test_ablation_selection_uses_cv_not_test():
    table = pd.read_csv(REPORTS_DIR / 'tree_ablation.csv')
    selected = best_ablation_rows(table)
    assert len(selected) == 4
    for name, label in [('all_13', 'All 13 features'), ('job_satisfaction_only', 'Job satisfaction only'), ('without_job_satisfaction', 'Without job satisfaction'), ('dummy', 'Dummy baseline')]:
        expected = table.loc[table['features'] == name, 'cv_f1_macro'].max()
        assert selected.loc[selected['features'] == label, 'cv_f1_macro'].iloc[0] == expected
