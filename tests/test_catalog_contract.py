"""The contract layer must not be filed as an ordinary receipt."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('catalog', ROOT / 'tools/catalog_data_assets.py')
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


class ContractType(unittest.TestCase):
    def test_bundle_and_schema_are_contracts(self):
        self.assertEqual(catalog.classify(Path('contracts/result_bundle.json')), 'contract')
        self.assertEqual(catalog.classify(Path('contracts/result_bundle.schema.json')), 'contract')

    def test_paper_contract_is_a_contract_not_a_document(self):
        self.assertEqual(catalog.classify(Path('PAPER_CONTRACT.md')), 'contract')

    def test_ordinary_receipts_stay_receipts(self):
        self.assertEqual(catalog.classify(Path('results/run/summary.json')), 'receipt_json')

    def test_validator_is_still_code(self):
        self.assertEqual(catalog.classify(Path('contracts/validate_bundle.py')), 'code')

    def test_latex_residue_wins_over_contract_like_names(self):
        self.assertEqual(catalog.classify(Path('contracts/x.aux')), 'build_artifact')


if __name__ == '__main__':
    unittest.main()
