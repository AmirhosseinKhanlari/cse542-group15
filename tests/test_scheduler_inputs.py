"""ELF machine check used when staging native executables (no readelf/binutils on workers)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scheduler import inputs  # noqa: E402


def elf_header(machine, data=1):
    order = 'little' if data == 1 else 'big'
    # e_ident (16 bytes): magic, class 2 (64-bit), data, version 1; then e_type (2) and e_machine (2).
    ident = b'\x7fELF' + bytes([2, data, 1]) + bytes(9)
    return ident + (2).to_bytes(2, order) + machine.to_bytes(2, order) + bytes(44)


class ElfMachineTest(unittest.TestCase):
    def write(self, payload):
        handle = tempfile.NamedTemporaryFile(delete=False)
        handle.write(payload)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return handle.name

    def test_x86_64_matches(self):
        self.assertTrue(inputs.elf_machine_matches(self.write(elf_header(62)), 'X86-64'))

    def test_aarch64_is_not_x86_64(self):
        path = self.write(elf_header(183))
        self.assertFalse(inputs.elf_machine_matches(path, 'X86-64'))
        self.assertTrue(inputs.elf_machine_matches(path, 'AArch64'))

    def test_big_endian_header(self):
        self.assertTrue(inputs.elf_machine_matches(self.write(elf_header(62, data=2)), 'X86-64'))

    def test_non_elf_and_truncated_files_fail(self):
        self.assertFalse(inputs.elf_machine_matches(self.write(b'#!/bin/sh\necho hi\n'), 'X86-64'))
        self.assertFalse(inputs.elf_machine_matches(self.write(elf_header(62)[:19]), 'X86-64'))
        self.assertFalse(inputs.elf_machine_matches(self.write(b''), 'X86-64'))

    def test_pinned_retrieval_binary_when_present(self):
        # The pinned mantis_bench (sha256 eca94058...) from the final evaluation; git-ignored, so optional.
        binary = Path(__file__).resolve().parents[1] / 'results/mantis-build-1796000678/mantis_bench'
        if not binary.is_file():
            self.skipTest('pinned mantis_bench not present locally')
        self.assertTrue(inputs.elf_machine_matches(binary, 'X86-64'))
        self.assertFalse(inputs.elf_machine_matches(binary, 'AArch64'))

    def test_unknown_machine_name_fails_closed(self):
        with self.assertRaises(inputs.StagingError):
            inputs.elf_machine_matches(self.write(elf_header(62)), 'MIPS')


if __name__ == '__main__':
    unittest.main()
