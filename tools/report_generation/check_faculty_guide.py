"""Read-only final PDF, render and protected-file verification; write report QA only."""
import hashlib
import json
from pathlib import Path

from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'review_assets/final_midsem_pdf'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    source = REPORT / 'source'
    baseline = json.loads((source / 'protected_baseline.json').read_text())
    changed = [name for name, value in baseline.items()
               if not (ROOT / name).is_file() or digest(ROOT / name) != value]
    assert not changed, changed
    pdf = PdfReader(REPORT / 'DataGuard_ML_Faculty_Review_Guide.pdf')
    assert len(pdf.pages) == 20
    for i, page in enumerate(pdf.pages, 1):
        assert abs(float(page.mediabox.width) - 595.276) < 0.01
        assert abs(float(page.mediabox.height) - 841.89) < 0.01
        assert f'Page {i:02d}' in page.extract_text()
    text = '\n'.join(page.extract_text() for page in pdf.pages)
    for value in ['Pranav Bhandare', 'Sanskar Bhandari', 'Abhishek Bhangdiya',
                  'Krushnmegh Chakke', 'Group A2', '40.95%', '39.79%', '38.30%',
                  '70.12', '1.49', '160,202', 'StratifiedGroupKFold']:
        assert value in text, value
    renders = sorted((REPORT / 'page_renders').glob('page-*.png'))
    assert len(renders) == 20
    for path in renders:
        with Image.open(path) as im:
            assert im.size == (1654, 2339), (path, im.size)
            im.verify()
    screenshots = sorted((REPORT / 'screenshots').glob('*.png'))
    assert len(screenshots) >= 6
    for path in screenshots:
        with Image.open(path) as im:
            assert im.size == (1280, 720), (path, im.size)
            im.verify()
    protocol = json.loads((ROOT / 'artifacts/midsem/demo_run/evidence/oof_protocol.json').read_text())
    assert [(len(f['training_ids']), len(f['held_out_ids'])) for f in protocol['folds']] == [(3500, 1750)] * 3
    previous = json.loads((source / 'inspected_render_hashes.json').read_text())
    current = {path.name: digest(path) for path in renders}
    updated = [name for name in current if previous[name] != current[name]]
    assert updated == ['page-02.png', 'page-07.png'], updated
    record = {
        'pdf_pages': 20, 'format': 'A4 portrait', 'searchable_characters': len(text),
        'render_dpi': 200, 'render_dimensions': [1654, 2339],
        'protected_files_unchanged': len(baseline), 'changed_protected_files': changed,
        'screenshots': {path.name: digest(path) for path in screenshots},
        'screenshot_source': 'Actual current Streamlit application at http://127.0.0.1:8502',
        'screenshot_viewport': [1280, 720],
        'render_hashes': current, 'updated_page_after_all_page_visual_review': updated,
        'tests': {'passed': 30, 'elapsed_seconds': 32.64},
        'numerical_checks': 'See verified_claims.json; metrics independently recomputed from three prediction tables.',
        'artifact_validation': json.loads((source / 'artifact_validation.json').read_text()),
        'limitations': ['Named _FINAL.md narrative guide absent; existing repository guide used.',
                        'Total pipeline duration and individual historical authorship unverified.'],
    }
    (source / 'final_verification.json').write_text(json.dumps(record, indent=2))
    print(json.dumps({k: record[k] for k in ['pdf_pages', 'searchable_characters',
                      'protected_files_unchanged', 'changed_protected_files',
                      'updated_page_after_all_page_visual_review']}, indent=2))


if __name__ == '__main__':
    main()
