"""Counterexamples for the data-only roadgraph interpreter (no pickle loading)."""
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from inspect_hengzhou_roadgraph import decode, extract_graph, Rejected


class Unsafe:
    def __reduce__(self):
        return (os.system, ('echo SHOULD_NEVER_EXECUTE',))


class RoadgraphInterpreterTests(unittest.TestCase):
    def test_real_numeric_arrays_protocol4_and5(self):
        for protocol in (4, 5):
            for dtype in ('int32', 'float64', '>f8', 'complex128', 'bool'):
                for a in (np.arange(12).reshape(3, 4).astype(dtype),
                          np.asfortranarray(np.arange(6).reshape(2, 3).astype(dtype)),
                          np.array([], dtype=dtype), np.array(3, dtype=dtype)):
                    with self.subTest(protocol=protocol, dtype=dtype, shape=a.shape):
                        result, _ = decode(pickle.dumps({'nodes': a}, protocol=protocol))
                        np.testing.assert_array_equal(result['nodes'], a)
                        self.assertEqual(result['nodes'].dtype, a.dtype)

    def test_plain_containers_and_memo_alias(self):
        a = [1, 2, None, True, b'bytes']
        result, names = decode(pickle.dumps({'a': a, 'b': a}, protocol=4))
        self.assertEqual(result, {'a': a, 'b': a})
        self.assertEqual(names, [])

    def test_malicious_global_reduce_never_called(self):
        payload = pickle.dumps(Unsafe(), protocol=4)
        with patch('os.system', side_effect=AssertionError('unsafe call')) as fn:
            with self.assertRaisesRegex(Rejected, 'forbidden GLOBAL'):
                decode(payload)
            fn.assert_not_called()
        with self.assertRaisesRegex(Rejected, 'forbidden GLOBAL'):
            decode(b'cos\nsystem\n(S"echo SHOULD_NEVER_EXECUTE"\ntR.')

    def test_allowlisted_nonconstructor_reduce_refused(self):
        with self.assertRaisesRegex(Rejected, 'forbidden REDUCE'):
            decode(b'\x80\x04cnumpy\nndarray\n)R.')

    def test_reduce_requires_symbol(self):
        with self.assertRaisesRegex(Rejected, 'REDUCE requires'):
            decode(b'\x80\x04K\x01)R.')

    def test_object_and_structured_dtypes_refused(self):
        for a in (np.array([{'payload': 1}], dtype=object),
                  np.zeros(2, dtype=[('a', 'i4')])):
            with self.assertRaises(Rejected):
                decode(pickle.dumps(a, protocol=4))

    def test_unknown_instance_refused(self):
        with self.assertRaises(Rejected):
            decode(pickle.dumps(Path('anything'), protocol=4))

    def test_cycles_and_trailing_bytes_refused(self):
        a = []; a.append(a)
        with self.assertRaisesRegex(Rejected, 'cyclic'):
            decode(pickle.dumps(a, protocol=4))
        with self.assertRaisesRegex(Rejected, 'trailing'):
            decode(pickle.dumps([1], protocol=4) + b'extra')

    def test_truncated_bytes_and_unknown_opcode_refused(self):
        payload = pickle.dumps(np.arange(10), protocol=4)
        with self.assertRaises(Rejected): decode(payload[:-3])
        with self.assertRaisesRegex(Rejected, 'unsupported opcode'):
            decode(b'\x80\x04\x81.')  # NEWOBJ

    def test_oversized_input_and_expansion_budgets(self):
        with patch('inspect_hengzhou_roadgraph.MAX_BYTES', 8):
            with self.assertRaisesRegex(Rejected, 'byte limit'):
                decode(b'0' * 9)
        a = [0]
        for _ in range(12): a = [a, a]
        with patch('inspect_hengzhou_roadgraph.MAX_OPS', 1000):
            with self.assertRaisesRegex(Rejected, 'expanded container'):
                decode(pickle.dumps(a, protocol=4))

    def test_numpy_scalar(self):
        actual, _ = decode(pickle.dumps(np.float64(2.5), protocol=4))
        self.assertEqual(actual, 2.5)

    def test_export_numeric_only_and_endpoint_validation(self):
        graph = {'nodes': np.array([[5., 95.], [15., 85.]]),
                 'edges': [(0, 1, float(np.sqrt(200)), .2, 'road', False,
                            np.array([0, 1], dtype='i4'), np.array([0, 1], dtype='i4'))]}
        grid = {'x0': 0, 'x1': 100, 'y0': 0, 'y1': 100, 'W': 10, 'H': 10, 'crs': 'test'}
        with tempfile.TemporaryDirectory() as folder:
            summary = extract_graph(graph, grid, Path(folder))
            with np.load(Path(folder) / 'roadgraph_numeric.npz', allow_pickle=False) as saved:
                self.assertEqual(saved['sample_offsets'].tolist(), [0, 2])
                self.assertTrue(all(not saved[k].dtype.hasobject for k in saved.files))
            self.assertEqual(summary['checks']['sample_endpoint_max_pixel_error'], 0)
            self.assertEqual(summary['checks']['endpoint_error_by_location']['start_inside_grid']['count'], 1)
            self.assertEqual(summary['checks']['endpoint_error_by_location']['start_outside_grid']['count'], 0)
            graph['nodes'][0, 0] = -15.
            summary = extract_graph(graph, grid, Path(folder))
            self.assertEqual(summary['checks']['endpoint_error_by_location']['start_outside_grid']['max_pixel_error'], 2)
            self.assertEqual(summary['checks']['endpoint_error_by_location']['end_inside_grid']['max_pixel_error'], 0)
            graph['edges'][0] = (0, 9, *graph['edges'][0][2:])
            with self.assertRaisesRegex(Rejected, 'invalid edge endpoint'):
                extract_graph(graph, grid, Path(folder))


if __name__ == '__main__':
    unittest.main()
