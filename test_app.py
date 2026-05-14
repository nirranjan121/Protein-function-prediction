import unittest
from prediction_logic import predict_protein_function

class TestPredictionLogic(unittest.TestCase):
    
    def test_empty_input(self):
        result = predict_protein_function("")
        self.assertIn('error', result)
        self.assertEqual(result['error'], 'Input cannot be empty. Please provide a FASTA sequence.')

    def test_whitespace_input(self):
        result = predict_protein_function("   \n  \t  ")
        self.assertIn('error', result)
        self.assertEqual(result['error'], 'Input cannot be empty. Please provide a FASTA sequence.')

    def test_missing_fasta_header(self):
        result = predict_protein_function("MTEITAAMVKELRES")
        self.assertIn('error', result)
        self.assertEqual(result['error'], 'Invalid format. Sequence must start with a FASTA header (e.g., >ProteinName).')

    def test_empty_sequence_after_header(self):
        result = predict_protein_function(">ProteinName\n   \n")
        self.assertIn('error', result)
        self.assertEqual(result['error'], 'FASTA sequence is empty after the header.')

    def test_invalid_characters(self):
        # 'B', 'J', 'O', 'U', 'X', 'Z' are not in VOCAB = 'ACDEFGHIKLMNPQRSTVWY'
        # Let's test with 'X' and '1'
        result = predict_protein_function(">ProteinName\nMTEITAAMVKELXRES1")
        self.assertIn('error', result)
        self.assertTrue(result['error'].startswith('Sequence contains invalid characters:'))
        self.assertIn('X', result['error'])
        self.assertIn('1', result['error'])

    # Not testing the actual prediction in detail here because that requires models/data loaded,
    # and we want these tests to run fast/independent of model loading if possible.
    # But since predict_protein_function loads models at the module level, we at least test the validation blocks.

if __name__ == '__main__':
    unittest.main()
