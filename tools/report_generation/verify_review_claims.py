"""Read-only scientific inspection for the faculty PDF; writes report sources only."""
import ast
import hashlib
import json
import pickle
import sys
from pathlib import Path
from PIL import Image
import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from dataguard.evaluation.metrics import classification_metrics, evaluate_detector
from dataguard.utils.demo import check_saved_demo
from dataguard.contracts.validators import validate_probabilities

OUT = ROOT / 'review_assets/final_midsem_pdf'
SOURCE = OUT / 'source'
SOURCE.mkdir(parents=True, exist_ok=True)
for name in ['screenshots', 'page_renders']:
    (OUT / name).mkdir(exist_ok=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    protected = {}
    inspected = []
    imports = set()
    for group in ['src', 'scripts', 'app', 'tests', 'configs', 'docs', 'artifacts', 'data']:
        for p in (ROOT / group).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts:
                continue
            protected[p.relative_to(ROOT).as_posix()] = sha(p)
            if p.suffix in ['.py', '.md', '.json', '.yaml', '.txt', '.csv']:
                content = p.read_text(encoding='utf-8', errors='replace')
                inspected.append({'path': p.relative_to(ROOT).as_posix(), 'characters': len(content)})
                if p.suffix == '.py':
                    for node in ast.walk(ast.parse(content)):
                        if isinstance(node, ast.Import):
                            imports.update(n.name.split('.')[0] for n in node.names)
                        elif isinstance(node, ast.ImportFrom) and node.module:
                            imports.add(node.module.split('.')[0])
    for name in ['README.md', 'BUILD_STATUS.md', 'requirements.txt', 'requirements-lock.txt', 'pyproject.toml']:
        p = ROOT / name
        inspected.append({'path': name, 'characters': len(p.read_text(encoding='utf-8'))})
        protected[name] = sha(p)
    (SOURCE / 'protected_baseline.json').write_text(json.dumps(protected, indent=2))
    run = ROOT / 'artifacts/midsem/demo_run'
    manifest = json.loads((run / 'run_manifest.json').read_text())
    config = manifest['config']
    tables = {p.relative_to(run).as_posix(): pd.read_parquet(p) for p in run.rglob('*.parquet')}
    samples = tables['manifests/samples.parquet']
    evidence = tables['evidence/evidence.parquet']
    scores = tables['scores/scores.parquet']
    truth_path = ROOT / 'data/evaluator_only/midsem_v1_truth.parquet'
    truth = pd.read_parquet(truth_path)
    base_truth = truth[truth.sample_id.str[-8:].astype(int) < 50000]
    metrics = json.loads((run / 'metrics/comparison.json').read_text())
    logs = {}
    checkpoints = {}
    for row in metrics:
        suffix = f"{row['condition']}_seed{row['seed']}"
        prediction = tables[f'predictions/{suffix}.parquet']
        calculated = classification_metrics(prediction.evaluation_label, prediction.predicted_label)
        for key in calculated:
            assert calculated[key] == row[key], (suffix, key)
        validate_probabilities(prediction[[f'p_class_{i}' for i in range(10)]].to_numpy())
        log = pd.read_csv(run / f'logs/{suffix}_training_log.csv')
        assert log.epoch.tolist() == list(range(1, config['training']['epochs'] + 1))
        logs[suffix] = log.to_dict('records')
        checkpoint = torch.load(run / f'models/{suffix}.pt', map_location='cpu', weights_only=True)
        checkpoints[suffix] = {'parameters': sum(t.numel() for t in checkpoint['state_dict'].values()),
                               'model_id': checkpoint['model_id'], 'seed': checkpoint['seed']}
    measured_detector = json.loads((run / 'metrics/detector_metrics.json').read_text())
    assert evaluate_detector(samples, evidence, scores, run, config) == measured_detector
    oof = tables['evidence/oof_predictions.parquet']
    validate_probabilities(oof[[f'p_class_{i}' for i in range(10)]].to_numpy())
    assert evidence.merge(oof[['sample_id', 'fold_id']], on='sample_id').groupby('duplicate_group_id').fold_id.nunique().max() == 1
    selected = tables['versions/v1/selected_samples.parquet']
    excluded = tables['versions/v1/excluded_samples.parquet']
    assert set(selected.sample_id).isdisjoint(excluded.sample_id)
    assert set(selected.sample_id) | set(excluded.sample_id) == set(samples.sample_id)
    assert set(samples.source_index).isdisjoint(tables['manifests/validation_manifest.parquet'].source_index)
    component_score = 100 * (scores.L * config['scoring']['label_weight'] + scores.A * config['scoring']['anomaly_weight'] + scores.D * config['scoring']['duplicate_weight'] + scores.Q * config['scoring']['quality_weight'])
    assert np.allclose(component_score, scores.priority_score)
    summary = json.loads((run / 'scores/audit_summary.json').read_text())
    assert np.isclose(summary['heuristic_trust_index'], 100 - scores.priority_score.mean())
    raw = ROOT / 'data/raw/cifar-10-batches-py'
    train_labels = []
    train_pixels = []
    for i in range(1, 6):
        with (raw / f'data_batch_{i}').open('rb') as f:
            batch = pickle.load(f, encoding='bytes')
            train_labels.extend(batch[b'labels'])
            train_pixels.extend(batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
    with (raw / 'test_batch').open('rb') as f:
        test_labels = pickle.load(f, encoding='bytes')[b'labels']
    original_indices = tables['manifests/subset_manifest.parquet'].source_index
    original_counts = np.bincount(np.asarray(train_labels)[original_indices], minlength=10)
    examples = []
    for family in ['label_flip', 'degradation', 'exact_duplicate']:
        answer_row = truth[truth.issue_types.map(lambda x: family in x)].iloc[0]
        sample = samples.set_index('sample_id').loc[answer_row.sample_id]
        original_image = SOURCE / f'{family}_original.png'
        Image.fromarray(train_pixels[int(sample.source_index)]).save(original_image)
        examples.append({'family': family, 'sample_id': answer_row.sample_id,
                         'original_image': original_image.relative_to(ROOT).as_posix(),
                         'observed_image': sample.relative_path_or_source_ref,
                         'reference_label': int(answer_row.reference_label), 'observed_label': int(sample.observed_label)})
    fitted = {}
    for path in (run / 'models').glob('*.joblib'):
        model = joblib.load(path)
        if isinstance(model, dict):
            fitted[path.name] = {'pca_components': model['pca'].n_components_, 'forest_estimators': model['model'].n_estimators}
        elif hasattr(model, 'n_clusters'):
            fitted[path.name] = {'clusters': model.n_clusters}
        else:
            fitted[path.name] = {'steps': [type(value).__name__ for _, value in model.steps]}
    sid = 'cifar10_train_00050186'
    ev = evidence.set_index('sample_id').loc[sid]
    sc = scores.set_index('sample_id').loc[sid]
    answer = truth.set_index('sample_id').loc[sid]
    trace = {'sample_id': sid, 'counterpart': ev.representative_id, 'image_ref': ev.relative_path_or_source_ref,
             'observed_label': int(ev.observed_label), 'suggested_label': int(ev.top_probable_label),
             'reference_label': int(answer.reference_label), 'truth_issue_types': list(answer.issue_types),
             'group_size': int(ev.group_size), 'cluster_id': int(ev.cluster_id), 'label_quality': float(ev.label_quality),
             'components': {k: float(sc[k]) for k in 'LADQ'}, 'priority': float(sc.priority_score),
             'action': sc.suggested_action, 'selected': sid in set(selected.sample_id)}
    claims = {'run': {'run_id': manifest['run_id'], 'state': manifest['state'], 'created_at': manifest['created_at'],
                     'completed_at': manifest['completed_at'], 'environment': manifest['environment'],
                     'commit': manifest.get('verified_git_commit'), 'tag': manifest.get('verified_tag'),
                     'config_hash': manifest['config_hash'], 'measured_total_runtime': manifest.get('last_execution')},
              'preflight': check_saved_demo(ROOT), 'counts': {'official_train': len(train_labels), 'official_test': len(test_labels),
                  'audit_base': len(original_indices), 'per_source_class': original_counts.tolist(), 'observed': len(samples),
                  'validation': len(tables['manifests/validation_manifest.parquet']), 'test': len(tables['manifests/test_manifest.parquet']),
                  'base_flips': int(base_truth.issue_types.map(lambda x: 'label_flip' in x).sum()),
                  'base_blur': int(base_truth.issue_types.map(lambda x: 'degradation' in x).sum()),
                  'appended_copies': int(truth.issue_types.map(lambda x: 'exact_duplicate' in x).sum()),
                  'label_occurrences': int(truth.issue_types.map(lambda x: 'label_flip' in x).sum()),
                  'blur_occurrences': int(truth.issue_types.map(lambda x: 'degradation' in x).sum()),
                  'selected': len(selected), 'excluded': len(excluded), 'label_overlay': len(tables['versions/v1/label_overlay.parquet'])},
              'action_counts': tables['versions/v1/decision_manifest.parquet'].action.value_counts().to_dict(),
              'audit_index': summary['heuristic_trust_index'], 'signal_counts': summary['signal_counts'],
              'metrics': metrics, 'detector_metrics': measured_detector, 'training_logs': logs, 'checkpoints': checkpoints,
              'embeddings': {'shape': list(np.load(run / 'embeddings/embeddings.npy', mmap_mode='r').shape),
                             'metadata': json.loads((run / 'embeddings/extractor.json').read_text())},
              'fitted_models': fitted, 'trace': trace, 'config': config, 'imports': sorted(imports), 'examples': examples,
              'table_rows': {key: len(frame) for key, frame in tables.items()},
              'sources': {'counts': 'manifests/*.parquet; data/raw/cifar-10-batches-py; evaluator truth',
                          'actions': 'versions/v1/decision_manifest.parquet', 'index': 'scores/scores.parquet; scores/audit_summary.json',
                          'cnn_metrics': 'metrics/comparison.json; predictions/*_seed42.parquet',
                          'detectors': 'metrics/detector_metrics.json; evaluator truth + evidence',
                          'sample_trace': 'evidence/evidence.parquet; scores/scores.parquet; evaluator truth; versions/v1',
                          'runtime': 'run_manifest.json has no verified total elapsed runtime',
                          'ownership': 'README.md; docs/MIDSEM_TEAM_CONTRIBUTION_AND_VIVA_GUIDE.md: review responsibilities, not historical authorship'},
              'main_narrative_source': 'docs/MIDSEM_TEAM_CONTRIBUTION_AND_VIVA_GUIDE.md',
              'missing_named_source': 'DataGuard_ML_MIDSEM_TEAM_CONTRIBUTION_AND_VIVA_GUIDE_FINAL.md',
              'inspection': inspected}
    (SOURCE / 'verified_claims.json').write_text(json.dumps(claims, indent=2))
    (SOURCE / 'narrative_source.md').write_text((ROOT / claims['main_narrative_source']).read_text(encoding='utf-8'), encoding='utf-8')
    print(json.dumps({key: claims[key] for key in ['counts', 'preflight', 'trace', 'checkpoints', 'fitted_models']}, indent=2))
    print(f'Read {len(inspected)} text sources; protected {len(protected)} files. No scientific artifacts written.')

if __name__ == '__main__':
    main()
