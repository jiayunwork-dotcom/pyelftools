#-------------------------------------------------------------------------------
# elftools tests
#
# Tests for the DWARF v5 .debug_names name index (DebugNames)
#
# This code is in the public domain
#-------------------------------------------------------------------------------
import io
import os
import struct
import unittest

from utils import run_exe

from elftools.common.exceptions import DWARFError
from elftools.dwarf.dwarfinfo import DwarfConfig, DWARFInfo
from elftools.elf.constants import SH_FLAGS
from elftools.elf.elffile import ELFFile

TESTDIR = os.path.join('test', 'testfiles_for_unittests')


# Expected (cu_ofs, relative die offset, tag) per name for the single-CU
# object files compiled from a small C source.
SINGLE_CU_EXPECTED = {
    'int':      [(0x00, 0x2e, 'DW_TAG_base_type')],
    'helper_a': [(0x00, 0x4d, 'DW_TAG_subprogram')],
    'func_a':   [(0x00, 0x32, 'DW_TAG_subprogram')],
    'global_a': [(0x00, 0x23, 'DW_TAG_variable')],
}

SINGLE_CU_EXPECTED_DWARF64 = {
    'int':      [(0x00, 0x46, 'DW_TAG_base_type')],
    'helper_a': [(0x00, 0x65, 'DW_TAG_subprogram')],
    'func_a':   [(0x00, 0x4a, 'DW_TAG_subprogram')],
    'global_a': [(0x00, 0x3b, 'DW_TAG_variable')],
}

MULTI_CU_EXPECTED = {
    'int': [(0x00, 0x2e, 'DW_TAG_base_type'),
            (0x69, 0x2e, 'DW_TAG_base_type'),
            (0xd2, 0x32, 'DW_TAG_base_type')],
    'helper_a': [(0x00, 0x4d, 'DW_TAG_subprogram')],
    'func_a':   [(0x00, 0x32, 'DW_TAG_subprogram')],
    'global_a': [(0x00, 0x23, 'DW_TAG_variable')],
    'helper_b': [(0x69, 0x4d, 'DW_TAG_subprogram')],
    'func_b':   [(0x69, 0x32, 'DW_TAG_subprogram')],
    'global_b': [(0x69, 0x23, 'DW_TAG_variable')],
    'main':     [(0xd2, 0x23, 'DW_TAG_subprogram')],
}

MERGED_EXPECTED = {
    'func_a': [(0x00, 0x32, 'DW_TAG_subprogram'),
               (0x69, 0x32, 'DW_TAG_subprogram'),
               (0xd2, 0x23, 'DW_TAG_subprogram')],
    'int': [(0x00, 0x2e, 'DW_TAG_base_type'),
            (0x69, 0x2e, 'DW_TAG_base_type'),
            (0xd2, 0x32, 'DW_TAG_base_type')],
}


def expected_entries(expected):
    return {name: [(cu, cu + rel, tag) for cu, rel, tag in entries]
            for name, entries in expected.items()}


def open_elf(filename):
    return open(os.path.join(TESTDIR, filename), 'rb')


class TestDebugNames(unittest.TestCase):
    def _check_expected(self, dwarfinfo, expected):
        debug_names = dwarfinfo.get_debug_names()
        self.assertIsNotNone(debug_names)

        expected_abs = expected_entries(expected)

        # Mapping semantics
        self.assertEqual(len(debug_names), len(expected_abs))
        self.assertEqual(sorted(debug_names.keys()),
                         sorted(expected_abs.keys()))
        # keys() and iteration agree, and each name appears once
        self.assertEqual(list(iter(debug_names)),
                         list(debug_names.keys()))
        self.assertEqual(len(set(debug_names.keys())),
                         len(debug_names))

        for name, entries in expected_abs.items():
            self.assertIn(name, debug_names)
            looked_up = debug_names[name]
            self.assertEqual(
                [(e.cu_ofs, e.die_ofs, e.tag) for e in looked_up],
                entries)
            # get() agrees with []
            self.assertIs(debug_names.get(name), looked_up)
            # die_ofs is an absolute .debug_info offset
            rel_by_cu = {cu: rel for cu, rel, _ in expected[name]}
            for e in looked_up:
                self.assertEqual(e.die_ofs - e.cu_ofs,
                                 rel_by_cu[e.cu_ofs])
                die = dwarfinfo.get_DIE_from_lut_entry(e)
                self.assertEqual(die.tag, e.tag)

        # Missing name: KeyError on [], None/default on get()
        with self.assertRaises(KeyError):
            debug_names['no_such_name']
        self.assertIsNone(debug_names.get('no_such_name'))
        sentinel = object()
        self.assertIs(debug_names.get('no_such_name', sentinel), sentinel)

    def test_single_cu_variants(self):
        # 32-bit DWARF, 32-bit little-endian target
        with open_elf('debug_names_32bit.o.elf') as f:
            self._check_expected(ELFFile(f).get_dwarf_info(),
                                 SINGLE_CU_EXPECTED)
        # 64-bit DWARF
        with open_elf('debug_names_dwarf64.o.elf') as f:
            self._check_expected(ELFFile(f).get_dwarf_info(),
                                 SINGLE_CU_EXPECTED_DWARF64)
        # 32-bit big-endian MIPS target
        with open_elf('debug_names_mips32be.o.elf') as f:
            self._check_expected(ELFFile(f).get_dwarf_info(),
                                 SINGLE_CU_EXPECTED)
        # 64-bit DWARF, big-endian MIPS target (DW_FORM_ref4 die offsets in a
        # 64-bit-format name index)
        with open_elf('debug_names_mips64be_dwarf64.o.elf') as f:
            self._check_expected(ELFFile(f).get_dwarf_info(),
                                 SINGLE_CU_EXPECTED_DWARF64)

    def test_shf_compressed_section(self):
        with open_elf('debug_names_compressed.o.elf') as f:
            elf = ELFFile(f)
            section = elf.get_section_by_name('.debug_names')
            # The section is compressed with the ELF SHF_COMPRESSED flag.
            self.assertTrue(section['sh_flags'] & SH_FLAGS.SHF_COMPRESSED)
            self._check_expected(elf.get_dwarf_info(), SINGLE_CU_EXPECTED)

    def test_linked_multi_cu(self):
        with open_elf('debug_names_multi_cu.so.elf') as f:
            di = ELFFile(f).get_dwarf_info()
            self.assertEqual(len(list(di.iter_CUs())), 3)
            self._check_expected(di, MULTI_CU_EXPECTED)
            # Entries keep section order; the repeated name "int" has one
            # entry per compilation unit.
            int_entries = di.get_debug_names()['int']
            self.assertEqual([e.cu_ofs for e in int_entries],
                             [0x00, 0x69, 0xd2])
            # The flat iterator preserves section positions: "int" shows up
            # at each contribution, not grouped together.
            flat = list(di.get_debug_names().iter_entries())
            flat_names = [name for name, _ in flat]
            self.assertEqual(len(flat), 10)
            self.assertEqual(flat_names.count('int'), 3)
            self.assertEqual(flat_names[:4],
                             ['int', 'helper_a', 'func_a', 'global_a'])
            self.assertEqual(flat_names[4:8],
                             ['int', 'helper_b', 'func_b', 'global_b'])
            self.assertEqual(flat_names[8:], ['int', 'main'])
            # Total number of entries matches the grouped mapping.
            self.assertEqual(len(flat),
                             sum(len(entries) for _, entries in
                                 di.get_debug_names().items()))

    def test_merged_contribution_with_type_units(self):
        # Hand-crafted single contribution covering three CUs, also
        # containing local and foreign type unit entries.
        with open_elf('debug_names_merged.so.elf') as f:
            di = ELFFile(f).get_dwarf_info()
            self.assertEqual(len(list(di.iter_CUs())), 3)
            self._check_expected(di, MERGED_EXPECTED)
            debug_names = di.get_debug_names()
            # The only entries of "helper_a" point at a type unit, so the
            # name is treated as absent.
            self.assertNotIn('helper_a', debug_names)
            self.assertIsNone(debug_names.get('helper_a'))

    def test_cpp_tags(self):
        with open_elf('debug_names_cpp.o.elf') as f:
            di = ELFFile(f).get_dwarf_info()
            debug_names = di.get_debug_names()
            # All tags resolve to DW_TAG_* strings and every entry points at
            # a matching DIE.
            for name, entries in debug_names.items():
                self.assertIsInstance(name, str)
                for entry in entries:
                    self.assertTrue(entry.tag.startswith('DW_TAG_'))
                    self.assertEqual(
                        di.get_DIE_from_lut_entry(entry).tag, entry.tag)
            self.assertIn('top_func', debug_names)
            self.assertEqual(
                debug_names['top_func'][0].tag, 'DW_TAG_subprogram')

    def test_section_absent(self):
        # An ELF without .debug_names
        with open_elf('sample_exe64.elf') as f:
            di = ELFFile(f).get_dwarf_info()
            self.assertIsNone(di.get_debug_names())

    def test_constructor_compatibility(self):
        # Old keyword construction (without debug_names_sec) still works.
        di = DWARFInfo(
            config=DwarfConfig(little_endian=True, machine_arch='x64',
                               default_address_size=8),
            debug_info_sec=None, debug_aranges_sec=None,
            debug_abbrev_sec=None, debug_frame_sec=None, eh_frame_sec=None,
            debug_str_sec=None, debug_loc_sec=None, debug_ranges_sec=None,
            debug_line_sec=None, debug_pubtypes_sec=None,
            debug_pubnames_sec=None, debug_addr_sec=None,
            debug_str_offsets_sec=None, debug_line_str_sec=None,
            debug_loclists_sec=None, debug_rnglists_sec=None,
            debug_sup_sec=None, gnu_debugaltlink_sec=None,
            debug_types_sec=None)
        self.assertIsNone(di.get_debug_names())


def _patched_elf(filename, patches):
    with open_elf(filename) as f:
        data = bytearray(f.read())
    with open_elf(filename) as f:
        elf = ELFFile(f)
        base = elf.get_section_by_name('.debug_names')['sh_offset']
    for offset, value in patches:
        data[base + offset:base + offset + len(value)] = value
    return ELFFile(io.BytesIO(bytes(data)))


class TestDebugNamesCorruption(unittest.TestCase):
    """ Corrupt .debug_names must not break access to other sections, but
        every read of the name index must raise DWARFError.
    """
    FILE = 'debug_names_multi_cu.so.elf'

    def _assert_corrupt(self, patches):
        elf = _patched_elf(self.FILE, patches)
        # These APIs stay usable.
        di = elf.get_dwarf_info()
        self.assertEqual(len(list(di.iter_CUs())), 3)
        self.assertIsNone(di.get_pubnames())
        # The object is returned...
        debug_names = di.get_debug_names()
        self.assertIsNotNone(debug_names)
        # ...but every access raises DWARFError, including for the data
        # parsed before the corrupted spot.
        for access in (
                lambda: len(debug_names),
                lambda: debug_names['main'],
                lambda: list(debug_names),
                lambda: 'main' in debug_names,
                lambda: debug_names.get('main'),
                lambda: list(debug_names.keys()),
                lambda: list(debug_names.items())):
            with self.assertRaises(DWARFError):
                access()

    def test_declared_length_past_section(self):
        self._assert_corrupt([(0x00, struct.pack('<I', 0x300))])

    def test_header_counts_overflow_length(self):
        self._assert_corrupt([(0x18, struct.pack('<I', 0x1000))])
        self._assert_corrupt([(0x1c, struct.pack('<I', 0x2000))])
        self._assert_corrupt([(0x08, struct.pack('<I', 0x1000))])

    def test_bucket_points_past_name_table(self):
        self._assert_corrupt([(0x38, struct.pack('<I', 10))])

    def test_entry_with_unknown_abbreviation(self):
        self._assert_corrupt([(0x83, b'\x55')])

    def test_entry_pool_offset_past_unit(self):
        self._assert_corrupt([(0x60, struct.pack('<I', 0x8000))])

    def test_name_offset_past_debug_str(self):
        self._assert_corrupt([(0x138 + 0x50,
                               struct.pack('<I', 0xffffff))])

    def test_corruption_in_last_contribution(self):
        # Bad bucket in the last contribution
        self._assert_corrupt([(0x138 + 0x30, struct.pack('<I', 99))])
        # Bad abbreviation code at the terminating byte of the very last
        # entry in the section
        self._assert_corrupt([(0x1a0, b'\x05')])

    def test_truncated_section(self):
        with open_elf(self.FILE) as f:
            good_elf = ELFFile(f)
            di = good_elf.get_dwarf_info()
        from elftools.dwarf.namelut import DebugNames
        short = DebugNames(io.BytesIO(b'\x98\x00\x00'), 3, di)
        with self.assertRaises(DWARFError):
            len(short)


class TestReadelfNamesDump(unittest.TestCase):
    SCRIPT = os.path.join('scripts', 'readelf.py')

    def test_names_dump_entry_lines(self):
        rc, output = run_exe(self.SCRIPT, [
            '--debug-dump=names',
            os.path.join(TESTDIR, 'debug_names_multi_cu.so.elf')])
        self.assertEqual(rc, 0)

        # Collect entry lines: lowercase hex offset without 0x, whitespace,
        # then the name - one line per (name, entry), in section order. The
        # repeated "int" appears at each of its three contributions.
        entry_lines = [line.strip() for line in output.splitlines()
                       if line.startswith('    ') and
                       not line.strip().startswith('Offset')]
        expected_lines = [
            '2e          int',
            '4d          helper_a',
            '32          func_a',
            '23          global_a',
            '2e          int',
            '4d          helper_b',
            '32          func_b',
            '23          global_b',
            '32          int',
            '23          main',
        ]
        self.assertEqual(entry_lines, expected_lines)

    def test_names_dump_absent_section(self):
        rc, output = run_exe(self.SCRIPT, [
            '--debug-dump=names',
            os.path.join(TESTDIR, 'sample_exe64.elf')])
        self.assertEqual(rc, 0)
        self.assertEqual(output, '')

    def test_other_dump_options_unaffected(self):
        # The pubnames dump must not gain any output for this file.
        rc, output = run_exe(self.SCRIPT, [
            '--debug-dump=pubnames',
            os.path.join(TESTDIR, 'debug_names_multi_cu.so.elf')])
        self.assertEqual(rc, 0)
        self.assertEqual(output, '')


if __name__ == '__main__':
    unittest.main()
