"""A clean-checkout replay must not overwrite committed result metadata."""
import sys
from pathlib import Path
from scripts.complete_experiments import main


def test_reproduction_uses_separate_validation_final_and_plan(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls=[]
    monkeypatch.setattr('scripts.complete_experiments.subprocess.run',lambda command,**kwargs:calls.append(command))
    monkeypatch.setattr(sys,'argv',['complete_experiments','--runs','outputs/reproduction-validation',
        '--output','outputs/reproduction-final','--plan','outputs/reproduction-plan.json',
        '--root','data/elliptic','--final-test','--rolling'])
    main()
    assert not any("scripts.train" in c for c in calls)
    assert Path('outputs/reproduction-plan.json').is_file()
    assert Path('outputs/reproduction-final/comparison-plan.json').is_file()
    for command in calls:
        if '--runs' in command:
            assert command[command.index('--runs')+1].startswith('outputs/reproduction-')
    final=next(c for c in calls if 'scripts.finalize' in c)
    assert final[final.index('--output')+1]=='outputs/reproduction-final'
    rolling=next(c for c in calls if 'rolling' in c)
    assert '--final-test' in rolling


def test_validation_default_never_scores_test(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr('scripts.complete_experiments.subprocess.run', lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr(sys, 'argv', ['complete_experiments'])
    main()
    assert not any('scripts.finalize' in c for c in calls)
    assert not any('--final-test' in c for c in calls)
    assert len([c for c in calls if 'scripts.run_suite' in c and '--plan-only' not in c]) == 3


def test_plan_ignores_stage_and_plot_edits_but_detects_model_change(monkeypatch, tmp_path):
    import pytest
    monkeypatch.chdir(tmp_path)
    Path('src').mkdir()
    Path('src/models.py').write_text('original')
    Path('src/plots.py').write_text('plot v1')
    monkeypatch.setattr('scripts.complete_experiments.subprocess.run', lambda *a, **k: None)
    monkeypatch.setattr(sys, 'argv', ['complete_experiments'])
    main()
    Path('src/plots.py').write_text('plot v2')
    monkeypatch.setattr(sys, 'argv', ['complete_experiments', '--final-test'])
    main()
    Path('src/models.py').write_text('changed')
    with pytest.raises(ValueError, match='Comparison plan changed'):
        main()


def test_final_matrix_rejects_stray_and_missing_runs(tmp_path):
    import pytest
    from scripts.finalize import validate_matrix
    (tmp_path / 'stray').mkdir()
    with pytest.raises(ValueError, match='Validation matrix mismatch'):
        validate_matrix(tmp_path)


def test_device_and_root_reach_all_execution_stages(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr('scripts.complete_experiments.subprocess.run', lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr(sys, 'argv', ['complete_experiments', '--root', 'synthetic', '--device', 'cpu'])
    main()
    monkeypatch.setattr(sys, 'argv', ['complete_experiments', '--root', 'synthetic', '--device', 'cpu', '--final-test'])
    main()
    for command in calls:
        if 'scripts.run_suite' in command or 'scripts.finalize' in command:
            assert command[command.index('--device') + 1] == 'cpu'
            assert command[command.index('--root') + 1] == 'synthetic'


def test_complete_matrix_rejects_mixed_dataset_root(tmp_path):
    import json
    import pytest
    from argparse import Namespace
    from scripts.run_suite import make_plan
    from scripts.finalize import validate_matrix
    for suite in ('neural', 'baselines', 'hybrid'):
        entries = make_plan(Namespace(suite=suite, models=None, features=['local', 'all'],
            edges=['real', 'shuffled', 'none'], seeds=[42, 43, 44], runs=str(tmp_path),
            root='synthetic', final_test=False, device='cpu', epochs=200, patience=20))
        for entry in entries:
            folder = Path(entry['output'])
            folder.mkdir()
            (folder/'config.json').write_text(json.dumps(entry['expected']))
            (folder/'metrics.json').write_text(json.dumps({'validation': {'illicit_f1': 0.5}, 'threshold': 0.5}))
            (folder/'per_timestep.csv').write_text('split,step\nvalidation,30\n')
            artifact = 'model.joblib' if entry['expected']['model'] in {'lr', 'rf', 'hybrid'} else 'best.pt'
            (folder/artifact).write_bytes(b'presence-only; estimator loading is tested separately')
    validate_matrix(tmp_path, 'synthetic')
    with pytest.raises(ValueError, match='Incompatible existing run'):
        validate_matrix(tmp_path, 'different-data')
