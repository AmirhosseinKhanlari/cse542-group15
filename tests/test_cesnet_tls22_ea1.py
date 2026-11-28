import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / 'experiments/cesnet_tls22_ea1.py'
SPEC = importlib.util.spec_from_file_location('cesnet_tls22_ea1', MODULE_PATH)
EA1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EA1)


def write_i64_npy(path, shape, values):
    dims = ', '.join(str(x) for x in shape)
    if len(shape) == 1:
        dims += ','
    header = f"{{'descr': '<i8', 'fortran_order': False, 'shape': ({dims}), }}"
    while (10 + len(header) + 1) % 16:
        header += ' '
    header += '\n'
    with open(path, 'wb') as stream:
        stream.write(b'\x93NUMPY\x01\x00')
        stream.write(struct.pack('<H', len(header)))
        stream.write(header.encode('latin1'))
        stream.write(struct.pack('<' + 'q' * len(values), *values))


class EATest(unittest.TestCase):
    def test_vote_and_cutoff_cell_oracle(self):
        histogram = [1, 2, 1, 0, 1, 3]
        configs = [{'k': 1, 'r': 0}, {'k': 2, 'r': 2}]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            # [configuration, query, class]
            write_i64_npy(out / 'votes.npy', (2, 2, 1), [1, 0, 3, 4])
            # [query, class, distance]
            write_i64_npy(out / 'cells.npy', (2, 1, 3), histogram)
            self.assertEqual(EA1.read_npy_i64(out / 'votes.npy'), ((2, 2, 1), [1, 0, 3, 4]))
            self.assertEqual(EA1.votes_and_cells_exact(out, histogram, 2, 2, configs, True), (True, True))
            write_i64_npy(out / 'votes.npy', (2, 2, 1), [2, 3, 0, 4])
            self.assertEqual(EA1.votes_and_cells_exact(out, histogram, 2, 2, configs, False), (False, None))

    def test_npy_reader_rejects_bad_shape_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'bad.npy'
            write_i64_npy(path, (2,), [1])
            with self.assertRaisesRegex(ValueError, 'payload length'):
                EA1.read_npy_i64(path)


if __name__ == '__main__':
    unittest.main()
