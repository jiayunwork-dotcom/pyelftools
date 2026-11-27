#-------------------------------------------------------------------------------
# Tests for PT_LOAD-backed virtual address reads and parser integration.
# This file is in the public domain.
#-------------------------------------------------------------------------------
from __future__ import annotations

import os
import struct
import tracemalloc
import unittest
from io import BytesIO

from elftools.common.exceptions import ELFAddressConflictError, ELFError
from elftools.elf.dynamic import DynamicSegment, _DynamicStringTable
from elftools.elf.elffile import ELFFile
from elftools.elf.hash import ELFHashTable, GNUHashTable
from elftools.elf.vaddr import VirtualAddressView


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE_DIR = os.path.join(REPO_ROOT, 'test', 'testfiles_for_unittests')
AARCH64 = os.path.join(FIXTURE_DIR, 'aarch64_super_stripped.elf')
ANDROID = os.path.join(FIXTURE_DIR, 'android_dyntags.so.elf')

PT_LOAD = 1


def read_fixture(path: str) -> bytes:
    with open(path, 'rb') as stream:
        return stream.read()


def _endian_prefix(little_endian: bool) -> str:
    return '<' if little_endian else '>'


def phdr_size(elfclass: int) -> int:
    return 56 if elfclass == 64 else 32


def ehdr_size(elfclass: int) -> int:
    return 64 if elfclass == 64 else 52


def pack_phdr(
    elfclass: int,
    *,
    p_type: int = PT_LOAD,
    p_flags: int = 5,
    p_offset: int = 0,
    p_vaddr: int = 0,
    p_paddr: int | None = None,
    p_filesz: int = 0,
    p_memsz: int | None = None,
    p_align: int = 1,
    little_endian: bool = True,
) -> bytes:
    if p_paddr is None:
        p_paddr = p_vaddr
    if p_memsz is None:
        p_memsz = p_filesz
    prefix = _endian_prefix(little_endian)
    if elfclass == 64:
        return struct.pack(
            prefix + 'IIQQQQQQ',
            p_type, p_flags, p_offset, p_vaddr, p_paddr,
            p_filesz, p_memsz, p_align,
        )
    return struct.pack(
        prefix + 'IIIIIIII',
        p_type, p_offset, p_vaddr, p_paddr,
        p_filesz, p_memsz, p_flags, p_align,
    )


def build_elf(segments: list[dict], elfclass: int = 64) -> bytes:
    """Build a small ELF containing only an Ehdr and program headers/data."""
    ehsize = ehdr_size(elfclass)
    phentsize = phdr_size(elfclass)
    phoff = ehsize
    phnum = len(segments)
    header_end = phoff + phnum * phentsize

    buf = bytearray(header_end)
    buf[0:16] = (
        b'\x7fELF'
        + bytes([2 if elfclass == 64 else 1, 1, 1, 0])
        + b'\x00' * 8
    )

    if elfclass == 64:
        struct.pack_into(
            '<HHIQQQIHHHHHH', buf, 16,
            2, 62, 1, 0, phoff, 0, 0,
            ehsize, phentsize, phnum, 0, 0, 0,
        )
    else:
        struct.pack_into(
            '<16sHHIIIIIHHHHHH', buf, 0,
            bytes(buf[0:16]), 2, 3, 1, 0, phoff, 0, 0,
            ehsize, phentsize, phnum, 0, 0, 0,
        )

    cursor = header_end
    for index, spec in enumerate(segments):
        data = spec.get('data', b'')
        offset = spec.get('offset')
        if offset is None:
            offset = (cursor + 7) & ~7
        if offset > len(buf):
            buf.extend(b'\x00' * (offset - len(buf)))
        if data:
            buf[offset:offset + len(data)] = data
        cursor = max(cursor, offset + len(data))

        filesz = spec.get('filesz', len(data))
        memsz = spec.get('memsz', filesz)
        phdr = pack_phdr(
            elfclass,
            p_offset=offset,
            p_vaddr=spec['vaddr'],
            p_filesz=filesz,
            p_memsz=memsz,
            p_flags=spec.get('flags', 5),
        )
        buf[phoff + index * phentsize:
            phoff + (index + 1) * phentsize] = phdr

    return bytes(buf)


def open_virtual(data: bytes) -> tuple[ELFFile, VirtualAddressView]:
    elf = ELFFile(BytesIO(data), virtual_address_view=True)
    view = elf.virtual_address_view
    assert view is not None
    return elf, view


class VirtualAddressViewTests(unittest.TestCase):
    def test_cross_segment_zero_fill_and_noncontiguous_offsets(self):
        data = build_elf([
            {
                'vaddr': 0x1000,
                'offset': 0x200,
                'data': b'AAAA',
                'memsz': 8,
            },
            {
                'vaddr': 0x1008,
                'offset': 0x900,
                'data': b'BBBB',
                'memsz': 4,
            },
        ])
        _, view = open_virtual(data)

        self.assertEqual(view.read(0x1000, 12), b'AAAA\x00\x00\x00\x00BBBB')
        self.assertEqual(view.read(0x1004, 4), b'\x00\x00\x00\x00')
        self.assertEqual(view.read(0x1008, 4), b'BBBB')

        # The file offsets are deliberately non-contiguous.
        self.assertNotEqual(0x200 + 8, 0x900)

    def test_unmapped_gap_is_an_error_not_zero_fill(self):
        data = build_elf([
            {'vaddr': 0x1000, 'data': b'AAAA', 'memsz': 8},
            {'vaddr': 0x2000, 'data': b'CCCC', 'memsz': 4},
        ])
        _, view = open_virtual(data)

        with self.assertRaises(ELFError) as cm:
            view.read(0x1000, 0x1004)
        self.assertNotIsInstance(cm.exception, ELFAddressConflictError)
        self.assertIn(hex(0x1008), str(cm.exception))

        with self.assertRaises(ELFError):
            view.read(0x1008, 4)

        # Stream prefix semantics stop before the gap; strict read() rejects.
        prefix, end = view.read_prefix(0x1004, 64)
        self.assertEqual(prefix, b'\x00' * 4)
        self.assertEqual(end, 0x1008)

    def test_cstring_nul_before_gap_is_valid(self):
        data = build_elf([
            {'vaddr': 0x1000, 'data': b'name\x00', 'memsz': 5},
        ])
        _, view = open_virtual(data)
        strings = _DynamicStringTable(view.stream, 0x1000)
        self.assertEqual(strings.get_string(0), 'name')

        with self.assertRaises(ELFError):
            view.read_cstring(0x1005)

    def test_consistent_overlaps_are_readable(self):
        payload = b'identical-bytes'
        data = build_elf([
            {'vaddr': 0x4000, 'offset': 0x300, 'data': payload},
            {'vaddr': 0x4000, 'offset': 0x800, 'data': payload},
        ])
        _, view = open_virtual(data)
        self.assertEqual(view.read(0x4000, len(payload)), payload)

    def test_inconsistent_overlap_reports_address_and_segment_numbers(self):
        data = build_elf([
            {'vaddr': 0x4000, 'offset': 0x300, 'data': b'\x01\x02\x03\x04'},
            {'vaddr': 0x4000, 'offset': 0x800,
             'data': b'\x01\xff\x03\x04'},
        ])
        elf, view = open_virtual(data)

        with self.assertRaises(ELFAddressConflictError) as cm:
            view.read(0x4000, 4)
        self.assertIsInstance(cm.exception, ELFError)
        self.assertEqual(cm.exception.address, 0x4001)
        self.assertEqual(cm.exception.segment_indices, (0, 1))
        message = str(cm.exception)
        self.assertIn('0x4001', message)
        self.assertIn('#0', message)
        self.assertIn('#1', message)

        # The ELFFile convenience API uses the same view.
        with self.assertRaises(ELFError):
            elf.read_address(0x4000, 4)

    def test_file_and_zero_overlap_uses_same_equality_rule(self):
        consistent = build_elf([
            {'vaddr': 0x5000, 'data': b'\x00\x00', 'memsz': 2},
            {'vaddr': 0x5000, 'filesz': 0, 'memsz': 2},
        ])
        _, consistent_view = open_virtual(consistent)
        self.assertEqual(consistent_view.read(0x5000, 2), b'\x00\x00')

        conflicting = build_elf([
            {'vaddr': 0x5100, 'data': b'\x00\x02', 'memsz': 2},
            {'vaddr': 0x5100, 'filesz': 0, 'memsz': 2},
        ])
        _, conflicting_view = open_virtual(conflicting)
        with self.assertRaises(ELFAddressConflictError) as cm:
            conflicting_view.read(0x5100, 2)
        self.assertEqual(cm.exception.address, 0x5101)
        self.assertEqual(cm.exception.segment_indices, (0, 1))

    def test_optional_context_mode(self):
        data = build_elf([{'vaddr': 0x1000, 'data': b'ABCD'}])
        elf = ELFFile(BytesIO(data))
        self.assertFalse(elf.has_virtual_address_view())
        with elf.virtual_address_mode() as view:
            self.assertTrue(elf.has_virtual_address_view())
            self.assertEqual(view.read(0x1000, 4), b'ABCD')
        self.assertFalse(elf.has_virtual_address_view())

    def test_reject_filesz_greater_than_memsz(self):
        data = build_elf([
            {'vaddr': 0x1000, 'data': b'1234', 'filesz': 4, 'memsz': 2},
        ])
        with self.assertRaises(ELFError):
            ELFFile(BytesIO(data), virtual_address_view=True)

    def test_reject_ranges_beyond_elf_bit_width(self):
        data64 = build_elf([
            {'vaddr': (1 << 64) - 0x10, 'filesz': 0, 'memsz': 0x20},
        ], 64)
        with self.assertRaises(ELFError):
            ELFFile(BytesIO(data64), virtual_address_view=True)

        data32 = build_elf([
            {'vaddr': 0xfffffff0, 'filesz': 0, 'memsz': 0x20},
        ], 32)
        with self.assertRaises(ELFError):
            ELFFile(BytesIO(data32), virtual_address_view=True)

        valid32 = build_elf([
            {'vaddr': 0xfffff000, 'filesz': 0, 'memsz': 0x1000},
        ], 32)
        _, view = open_virtual(valid32)
        self.assertEqual(view.read(0xfffff000, 16), b'\x00' * 16)
        with self.assertRaises(ELFError):
            view.read(0xffffffff, 2)

    def test_reject_declared_payload_past_input_length(self):
        data = build_elf([
            {
                'vaddr': 0x1000,
                'offset': 0x200,
                'data': b'short',
                'filesz': 16,
                'memsz': 16,
            },
        ])
        with self.assertRaises(ELFError) as cm:
            ELFFile(BytesIO(data), virtual_address_view=True)
        self.assertIn('exceeds input length', str(cm.exception))

    def test_huge_zero_fills_and_many_segments_stay_small(self):
        segment_count = 4096
        data = build_elf([
            {
                'vaddr': 0x10000,
                'offset': 0,
                'filesz': 0,
                'memsz': 1 << 60,
            }
            for _ in range(segment_count)
        ])
        elf = ELFFile(BytesIO(data))

        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            view = elf.enable_virtual_address_view()
            chunk = view.read(0x10000, 1024)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(chunk, b'\x00' * 1024)
        self.assertLessEqual(peak, 16 * 1024 * 1024)


#-------------------------------------------------------------------------------
# Fixture mutation helpers
#-------------------------------------------------------------------------------

def raw_phdr_format(elfclass: int, little_endian: bool) -> struct.Struct:
    prefix = '<' if little_endian else '>'
    if elfclass == 64:
        return struct.Struct(prefix + 'IIQQQQQQ')
    return struct.Struct(prefix + 'IIIIIIII')


def raw_phdr_fields(elf: ELFFile, index: int) -> tuple:
    fmt = raw_phdr_format(elf.elfclass, elf.little_endian)
    return fmt.unpack_from(elf.stream.getbuffer(), elf._segment_offset(index))


def phdr_sizes(elfclass: int, fields: tuple) -> tuple[int, int]:
    if elfclass == 64:
        return fields[5], fields[6]
    return fields[4], fields[5]


def find_spare_segment(data: bytes) -> int:
    elf = ELFFile(BytesIO(data))
    for index in range(elf.num_segments()):
        fields = raw_phdr_fields(elf, index)
        p_type = fields[0]
        filesz, memsz = phdr_sizes(elf.elfclass, fields)
        # PT_PHDR=6 and PT_DYNAMIC=2 are structurally important.  The two
        # selected fixtures have an otherwise unused zero-sized header.
        if filesz == 0 and memsz == 0 and p_type not in (2, 6):
            return index
    raise AssertionError('Fixture has no spare zero-sized program header')


def find_load_containing(
    elf: ELFFile,
    vaddr: int,
    length: int = 1,
) -> tuple[int, object]:
    end = vaddr + length
    for index in range(elf.num_segments()):
        header = elf._get_segment_header(index)
        if header['p_type'] != 'PT_LOAD':
            continue
        start = int(header['p_vaddr'])
        file_end = start + int(header['p_filesz'])
        if start <= vaddr and end <= file_end:
            return index, header
    raise AssertionError(f'No file-backed PT_LOAD contains {vaddr:#x}+{length}')


def write_phdr(buf: bytearray, elf: ELFFile, index: int, raw: bytes) -> None:
    start = elf._segment_offset(index)
    size = elf.structs.Elf_Phdr.sizeof()
    buf[start:start + size] = raw


def scatter_load_at(data: bytes, split_vaddr: int) -> tuple[bytes, int, int]:
    """Split one PT_LOAD at split_vaddr and move its tail to appended bytes."""
    probe = ELFFile(BytesIO(data))
    seg_index, header = find_load_containing(probe, split_vaddr, 1)
    spare_index = find_spare_segment(data)
    if spare_index == seg_index:
        raise AssertionError('Spare segment overlaps selected segment')

    vaddr = int(header['p_vaddr'])
    offset = int(header['p_offset'])
    filesz = int(header['p_filesz'])
    memsz = int(header['p_memsz'])
    flags = int(header['p_flags'])
    delta = split_vaddr - vaddr
    tail_size = filesz - delta
    tail = data[offset + delta:offset + filesz]

    buf = bytearray(data)
    new_offset = (len(buf) + 7) & ~7
    buf.extend(b'\x00' * (new_offset - len(buf)))
    new_offset = len(buf)
    buf.extend(tail)

    old_fields = list(raw_phdr_fields(probe, seg_index))
    if probe.elfclass == 64:
        old_fields[5] = delta
        old_fields[6] = delta
    else:
        old_fields[4] = delta
        old_fields[5] = delta
    old_phdr = raw_phdr_format(probe.elfclass, probe.little_endian).pack(
        *old_fields)
    write_phdr(buf, probe, seg_index, old_phdr)

    new_phdr = pack_phdr(
        probe.elfclass,
        p_flags=flags,
        p_offset=new_offset,
        p_vaddr=split_vaddr,
        p_paddr=int(header['p_paddr']) + delta,
        p_filesz=tail_size,
        p_memsz=memsz - delta,
        p_align=1,
        little_endian=probe.little_endian,
    )
    write_phdr(buf, probe, spare_index, new_phdr)
    return bytes(buf), seg_index, spare_index


def add_conflicting_overlay(
    data: bytes,
    vaddr: int,
    length: int,
    flip_offset: int = 0,
) -> tuple[bytes, int, int, int]:
    """Add a second PT_LOAD over vaddr with one flipped payload byte."""
    probe = ELFFile(BytesIO(data))
    seg_index, header = find_load_containing(probe, vaddr, length)
    spare_index = find_spare_segment(data)

    file_offset = int(header['p_offset']) + (vaddr - int(header['p_vaddr']))
    overlay = bytearray(data[file_offset:file_offset + length])
    if len(overlay) != length:
        raise AssertionError('Overlay range is outside fixture bytes')
    overlay[flip_offset] ^= 0xFF

    buf = bytearray(data)
    new_offset = (len(buf) + 7) & ~7
    buf.extend(b'\x00' * (new_offset - len(buf)))
    new_offset = len(buf)
    buf.extend(overlay)

    phdr = pack_phdr(
        probe.elfclass,
        p_flags=int(header['p_flags']),
        p_offset=new_offset,
        p_vaddr=vaddr,
        p_paddr=vaddr,
        p_filesz=length,
        p_memsz=length,
        p_align=1,
        little_endian=probe.little_endian,
    )
    write_phdr(buf, probe, spare_index, phdr)
    return (
        bytes(buf),
        vaddr + flip_offset,
        seg_index,
        spare_index,
    )


def get_dynamic(elf: ELFFile) -> DynamicSegment:
    segment = next(seg for seg in elf.iter_segments('PT_DYNAMIC'))
    assert isinstance(segment, DynamicSegment)
    return segment


def hash_snapshot(data: bytes, enabled: bool) -> dict:
    elf = ELFFile(BytesIO(data), virtual_address_view=enabled)
    dyn = get_dynamic(elf)
    names = [symbol.name for symbol in dyn.iter_symbols()]
    unique_names = sorted({name for name in names if name})

    result = {'names': names, 'elfhash': {}, 'gnuhash': {}}

    ptr, offset = dyn.get_table_offset('DT_HASH')
    if ptr is not None and offset is not None:
        table = ELFHashTable(elf, offset, None, dyn)
        for name in unique_names:
            symbol = table.get_symbol(name)
            result['elfhash'][name] = (
                None if symbol is None else
                (int(symbol['st_name']), int(symbol['st_value']))
            )

    ptr, offset = dyn.get_table_offset('DT_GNU_HASH')
    if ptr is not None and offset is not None:
        table = GNUHashTable(elf, offset, dyn)
        for name in unique_names:
            symbol = table.get_symbol(name)
            result['gnuhash'][name] = (
                None if symbol is None else
                (int(symbol['st_name']), int(symbol['st_value']))
            )

    return result


class FixtureLayoutTests(unittest.TestCase):
    def test_enabled_original_layout_matches_disabled_flow(self):
        for path in (AARCH64, ANDROID):
            with self.subTest(path=os.path.basename(path)):
                data = read_fixture(path)
                disabled = hash_snapshot(data, False)
                enabled = hash_snapshot(data, True)
                self.assertEqual(enabled['names'], disabled['names'])
                self.assertEqual(enabled['elfhash'], disabled['elfhash'])
                self.assertEqual(enabled['gnuhash'], disabled['gnuhash'])

    def test_scattered_aarch64_tables(self):
        data = read_fixture(AARCH64)
        original = hash_snapshot(data, False)

        probe = ELFFile(BytesIO(data))
        dyn = get_dynamic(probe)
        sym_size = probe.structs.Elf_Sym.sizeof()
        split_addresses = [
            dyn['p_vaddr'] + dyn._tagsize // 2,
            dyn.get_table_offset('DT_SYMTAB')[0] + sym_size // 2,
            dyn.get_table_offset('DT_STRTAB')[0] + 4,
            dyn.get_table_offset('DT_HASH')[0] + 4,
        ]

        for split in split_addresses:
            with self.subTest(split=hex(split)):
                scattered, _, _ = scatter_load_at(data, split)
                snapshot = hash_snapshot(scattered, True)
                self.assertEqual(snapshot['names'], original['names'])
                self.assertEqual(snapshot['elfhash'], original['elfhash'])

                elf = ELFFile(BytesIO(scattered), virtual_address_view=True)
                view = elf.virtual_address_view
                self.assertIsNotNone(view)
                assert view is not None
                self.assertEqual(
                    view.read(split, 8),
                    view.read(split, 8),
                )

    def test_scattered_android_tables(self):
        data = read_fixture(ANDROID)
        original = hash_snapshot(data, False)

        probe = ELFFile(BytesIO(data))
        dyn = get_dynamic(probe)
        sym_size = probe.structs.Elf_Sym.sizeof()
        split_addresses = [
            dyn['p_vaddr'] + dyn._tagsize // 2,
            dyn.get_table_offset('DT_SYMTAB')[0] + sym_size // 2,
            dyn.get_table_offset('DT_STRTAB')[0] + 4,
            dyn.get_table_offset('DT_GNU_HASH')[0] + 8,
        ]

        for split in split_addresses:
            with self.subTest(split=hex(split)):
                scattered, _, _ = scatter_load_at(data, split)
                snapshot = hash_snapshot(scattered, True)
                self.assertEqual(snapshot['names'], original['names'])
                self.assertEqual(snapshot['gnuhash'], original['gnuhash'])

    def test_dynamic_symbol_conflict_is_rejected(self):
        data = read_fixture(AARCH64)
        probe = ELFFile(BytesIO(data))
        dyn = get_dynamic(probe)
        symtab = dyn.get_table_offset('DT_SYMTAB')[0]
        sym_size = probe.structs.Elf_Sym.sizeof()
        index = 1
        conflict_range = symtab + index * sym_size
        mutated, address, first_seg, second_seg = add_conflicting_overlay(
            data, conflict_range, sym_size, flip_offset=4)

        elf = ELFFile(BytesIO(mutated), virtual_address_view=True)
        with self.assertRaises(ELFAddressConflictError) as cm:
            elf.read_address(address, 1)
        self.assertEqual(cm.exception.address, address)
        self.assertIn(first_seg, cm.exception.segment_indices)
        self.assertIn(second_seg, cm.exception.segment_indices)

        dyn2 = get_dynamic(elf)
        with self.assertRaises(ELFError):
            dyn2.get_symbol(index)

    def test_dynamic_string_and_elf_hash_conflict_are_rejected(self):
        data = read_fixture(AARCH64)
        probe = ELFFile(BytesIO(data))
        dyn = get_dynamic(probe)
        symbol = dyn.get_symbol(3)
        strtab = dyn.get_table_offset('DT_STRTAB')[0]
        string_addr = strtab + int(symbol['st_name'])
        name = symbol.name.encode('utf-8')

        mutated, address, _, _ = add_conflicting_overlay(
            data, string_addr, len(name) + 1, flip_offset=1)

        elf = ELFFile(BytesIO(mutated), virtual_address_view=True)
        with self.assertRaises(ELFError):
            elf.read_address(address, 1)

        dyn2 = get_dynamic(elf)
        with self.assertRaises(ELFError):
            dyn2.get_symbol(3).name  # pylint: disable=expression-not-assigned

        _, offset = dyn2.get_table_offset('DT_HASH')
        hash_table = ELFHashTable(elf, offset, None, dyn2)
        with self.assertRaises(ELFError):
            hash_table.get_symbol('abort')

    def test_gnu_hash_lookup_conflict_is_rejected(self):
        data = read_fixture(ANDROID)

        # Find a symbol actually present in the GNU hash.
        probe = ELFFile(BytesIO(data), virtual_address_view=True)
        dyn = get_dynamic(probe)
        ptr, offset = dyn.get_table_offset('DT_GNU_HASH')
        hash_table = GNUHashTable(probe, offset, dyn, start_vaddr=ptr)
        candidate_index = next(iter(hash_table.params['buckets']))
        while candidate_index < hash_table.params['symoffset']:
            candidate_index = next(
                value for value in hash_table.params['buckets']
                if value >= hash_table.params['symoffset'])
        symbol = dyn.get_symbol(candidate_index)
        name = symbol.name

        chain_addr = (
            hash_table._chain_pos
            + (candidate_index - hash_table.params['symoffset'])
            * hash_table._wordsize
        )
        mutated, _, _, _ = add_conflicting_overlay(
            data, chain_addr, hash_table._wordsize, flip_offset=0)

        elf = ELFFile(BytesIO(mutated), virtual_address_view=True)
        dyn2 = get_dynamic(elf)
        ptr2, offset2 = dyn2.get_table_offset('DT_GNU_HASH')
        table2 = GNUHashTable(elf, offset2, dyn2, start_vaddr=ptr2)
        with self.assertRaises(ELFError):
            table2.get_symbol(name)


if __name__ == '__main__':
    unittest.main()
