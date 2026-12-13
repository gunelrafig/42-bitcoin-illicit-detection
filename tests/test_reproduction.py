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
    assert Path('outputs/reproduction-plan.json').is_file()
    assert Path('outputs/reproduction-final/comparison-plan.json').is_file()
    for command in calls:
        if '--runs' in command:
            assert command[command.index('--runs')+1].startswith('outputs/reproduction-')
    final=next(c for c in calls if 'scripts.finalize' in c)
    assert final[final.index('--output')+1]=='outputs/reproduction-final'
    rolling=next(c for c in calls if 'rolling' in c)
    assert '--final-test' in rolling
