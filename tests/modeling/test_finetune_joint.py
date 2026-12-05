"""Keep the published joint-target pilot usable alongside per-task fine-tuning."""
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')

from tests.modeling.test_finetune import tiny_encoder
from tests.modeling.test_history_runs import run_fixture


def test_joint_pilot_trains_both_targets_without_exporting_test_rows(tmp_path, tiny_encoder):
    from models.finetune_joint import run

    source, _, original = run_fixture(tmp_path)
    encoder = tiny_encoder()
    checkpoint = tmp_path / 'encoder'
    encoder.bert.save_pretrained(checkpoint)
    encoder.tokenizer.save_pretrained(checkpoint)
    initial_layer = {k: v.clone() for k, v in encoder.bert.encoder.layer[-1].state_dict().items()}
    args = Namespace(data=source, encoder=checkpoint, output=tmp_path / 'run',
                     tournament_filter='all', tournament_exclusions=None, device='cpu',
                     threads=1, tokens=16, batch_size=6, epochs=1, seed=42,
                     head_lr=0.003, encoder_lr=2e-5)
    run(args)

    predictions = pd.read_csv(args.output / 'validation_predictions.csv')
    assert predictions.interview_id.tolist() == [f'validation_{i}' for i in range(12)]
    assert set(predictions.split) == {'validation'}
    assert not predictions.next_relative.eq(123456.).any()
    assert predictions.loc[predictions.stage.eq('pre'), 'improved'].isna().all()
    for name in ['statistics', 'frozen', 'fine_tuned']:
        assert np.isfinite(predictions[name + '_relative']).all()
        post_prob = predictions.loc[predictions.stage.eq('post'), name + '_probability']
        assert np.isfinite(post_prob).all() and post_prob.between(0, 1).all()
        assert predictions.loc[predictions.stage.eq('pre'), name + '_probability'].isna().all()

    metrics = json.loads((args.output / 'metrics.json').read_text())
    assert set(metrics) == {'statistics', 'frozen', 'fine_tuned'}
    assert all(np.isfinite(row['MAE']) and np.isfinite(row['classification']['macro_F1'])
               for row in metrics.values())
    frozen = torch.load(args.output / 'frozen.pt', weights_only=True)
    tuned = torch.load(args.output / 'fine_tuned.pt', weights_only=True)
    assert frozen['final_layer'] is None
    assert any(not torch.equal(value, initial_layer[name]) for name, value in tuned['final_layer'].items())
    expected = original.loc[original.split.eq('train'), 'target']
    assert frozen['target_mean'] == pytest.approx(expected.mean())
    assert frozen['target_scale'] == pytest.approx(expected.std(ddof=0))
    saved_metrics = (args.output / 'metrics.json').read_bytes()
    with pytest.raises(FileExistsError):
        run(args)
    assert (args.output / 'metrics.json').read_bytes() == saved_metrics


@pytest.mark.parametrize('module', ['models.finetune_joint', 'models.finetune'])
def test_joint_pilot_published_cli_remains_available(module):
    result = subprocess.run([sys.executable, '-m', module, '--help'],
                            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--data' in result.stdout and '--encoder' in result.stdout and '--output' in result.stdout
    assert '--tournament-filter' in result.stdout
