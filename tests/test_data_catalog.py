"""Classification counterexamples for the repository data catalogue."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('catalog', ROOT / 'tools/catalog_data_assets.py')
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


class Classification(unittest.TestCase):
    def test_lightgbm_text_dump_is_weights_not_paper_text(self):
        p = Path('results/attachment1-search/tree/tree-l255-multiscale-experts-n2/east.txt')
        self.assertEqual(catalog.classify(p), 'model_weights')

    def test_paper_text_stays_text(self):
        p = Path('papers/txt/q1__qadi_2022.txt')
        self.assertEqual(catalog.classify(p), 'paper_text')

    def test_csv_gz_is_tabular_not_archive(self):
        self.assertEqual(catalog.classify(Path('results/x/unit_scores.csv.gz')), 'tabular_result')
        self.assertEqual(catalog.classify(Path('results/x/run.zip')), 'archive')

    def test_templates_are_official_material_not_papers(self):
        self.assertEqual(catalog.classify(Path('templates/submission-spec.pdf')), 'official_statement')
        self.assertEqual(catalog.classify(Path('papers/q1/qadi_2022.pdf')), 'paper_pdf')

    def test_latex_build_products_are_flagged(self):
        self.assertEqual(catalog.classify(Path('templates/latex/main.aux')), 'build_artifact')
        self.assertEqual(catalog.classify(Path('templates/latex/main.log')), 'build_artifact')


if __name__ == '__main__':
    unittest.main()
