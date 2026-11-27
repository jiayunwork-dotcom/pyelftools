#!/usr/bin/env python3
"""Terminal demonstration of the PT_LOAD-backed virtual address view.

The in-memory ELF mutation helpers live with the regression tests and are
reused here so the demo exercises exactly the same fixture transformations.

Run from anywhere with isolated Python and pass the two untrusted fixture
paths as arguments:

    python3 -I examples/virtual_address_view_demo.py \
        test/testfiles_for_unittests/aarch64_super_stripped.elf \
        test/testfiles_for_unittests/android_dyntags.so.elf
"""
from __future__ import annotations

import sys
import tracemalloc
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from elftools.common.exceptions import ELFError  # noqa: E402
from elftools.elf.elffile import ELFFile  # noqa: E402
from elftools.elf.hash import ELFHashTable, GNUHashTable  # noqa: E402
from test.test_virtual_address_view import (  # noqa: E402
    add_conflicting_overlay,
    build_elf,
    get_dynamic,
    hash_snapshot,
    scatter_load_at,
)


def heading(title: str) -> None:
    print('\n=== ' + title + ' ===')


def show_error(label: str, callback) -> None:
    try:
        callback()
    except ELFError as exc:
        print(f'{label}: rejected: {exc}')
    else:
        raise SystemExit(f'{label}: expected ELFError was not raised')


def synthetic_demo() -> None:
    heading('Cross-segment bytes, BSS zeros, gaps, and conflicts')
    data = build_elf([
        {'vaddr': 0x1000, 'offset': 0x200, 'data': b'AAAA', 'memsz': 8},
        {'vaddr': 0x1008, 'offset': 0x900, 'data': b'BBBB'},
    ])
    elf = ELFFile(BytesIO(data), virtual_address_view=True)
    print('read 0x1000+12:', elf.read_address(0x1000, 12))

    overlap = build_elf([
        {'vaddr': 0x2000, 'offset': 0x300, 'data': b'same-bytes'},
        {'vaddr': 0x2000, 'offset': 0x800, 'data': b'same-bytes'},
    ])
    overlap_elf = ELFFile(BytesIO(overlap), virtual_address_view=True)
    print('consistent overlap:', overlap_elf.read_address(0x2000, 10))

    show_error('read across unmapped gap',
               lambda: elf.read_address(0x1000, 0x1004))

    conflict = build_elf([
        {'vaddr': 0x4000, 'offset': 0x300, 'data': b'\x01\x02\x03\x04'},
        {'vaddr': 0x4000, 'offset': 0x800, 'data': b'\x01\xff\x03\x04'},
    ])
    conflict_elf = ELFFile(BytesIO(conflict), virtual_address_view=True)
    show_error('inconsistent overlapping segments',
               lambda: conflict_elf.read_address(0x4000, 4))

    file_zero = build_elf([
        {'vaddr': 0x5000, 'data': b'\x00\x02', 'memsz': 2},
        {'vaddr': 0x5000, 'filesz': 0, 'memsz': 2},
    ])
    file_zero_elf = ELFFile(BytesIO(file_zero), virtual_address_view=True)
    show_error('file byte versus zero-fill overlap',
               lambda: file_zero_elf.read_address(0x5000, 2))

    bad_filesz = build_elf([
        {'vaddr': 0x6000, 'data': b'1234', 'filesz': 4, 'memsz': 2},
    ])
    show_error('p_filesz > p_memsz',
               lambda: ELFFile(BytesIO(bad_filesz),
                               virtual_address_view=True))

    bad_payload = build_elf([
        {'vaddr': 0x7000, 'offset': 0x200, 'data': b'short',
         'filesz': 16, 'memsz': 16},
    ])
    show_error('payload past input EOF',
               lambda: ELFFile(BytesIO(bad_payload),
                               virtual_address_view=True))

    bad_width = build_elf([
        {'vaddr': (1 << 64) - 16, 'filesz': 0, 'memsz': 32},
    ])
    show_error('virtual interval past ELF64 width',
               lambda: ELFFile(BytesIO(bad_width),
                               virtual_address_view=True))


def memory_demo() -> None:
    heading('4096 segments and a 2^60-byte zero fill')
    data = build_elf([
        {'vaddr': 0x10000, 'offset': 0, 'filesz': 0,
         'memsz': 1 << 60}
        for _ in range(4096)
    ])
    elf = ELFFile(BytesIO(data))
    tracemalloc.start()
    tracemalloc.reset_peak()
    view = elf.enable_virtual_address_view()
    chunk = view.read(0x10000, 1024)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f'read {len(chunk)} zero bytes: {chunk == bytes(1024)}')
    print(f'tracemalloc peak after reset: {peak / 1024 / 1024:.3f} MiB')
    if peak > 16 * 1024 * 1024:
        raise SystemExit('memory peak exceeded 16 MiB')


def fixture_demo(aarch64_path: Path, android_path: Path) -> None:
    heading('Original fixtures: enabled view equals classic flow')
    aarch_data = aarch64_path.read_bytes()
    android_data = android_path.read_bytes()

    for label, data in (('aarch64 ELF hash', aarch_data),
                        ('android GNU hash', android_data)):
        classic = hash_snapshot(data, False)
        virtual = hash_snapshot(data, True)
        assert virtual['names'] == classic['names']
        assert virtual['elfhash'] == classic['elfhash']
        assert virtual['gnuhash'] == classic['gnuhash']
        print(f'{label}: {len(classic["names"])} symbols and identical '
              'hash results')

    heading('Scatter fixture tables across non-contiguous PT_LOAD tails')
    probe = ELFFile(BytesIO(aarch_data))
    dyn = get_dynamic(probe)
    sym_size = probe.structs.Elf_Sym.sizeof()
    splits = {
        'DT_SYMTAB entry': dyn.get_table_offset('DT_SYMTAB')[0] + sym_size // 2,
        'DT_STRTAB': dyn.get_table_offset('DT_STRTAB')[0] + 4,
        'DT_HASH': dyn.get_table_offset('DT_HASH')[0] + 4,
    }
    expected = hash_snapshot(aarch_data, False)
    for label, split in splits.items():
        scattered, _, spare = scatter_load_at(aarch_data, split)
        actual = hash_snapshot(scattered, True)
        assert actual['names'] == expected['names']
        assert actual['elfhash'] == expected['elfhash']
        print(f'aarch64 {label} crosses {split:#x}; spare phdr #{spare}; '
              'all symbols/ELF hash lookups match')

    probe = ELFFile(BytesIO(android_data))
    dyn = get_dynamic(probe)
    splits = {
        'DT_SYMTAB entry':
            dyn.get_table_offset('DT_SYMTAB')[0]
            + probe.structs.Elf_Sym.sizeof() // 2,
        'DT_STRTAB': dyn.get_table_offset('DT_STRTAB')[0] + 4,
        'DT_GNU_HASH': dyn.get_table_offset('DT_GNU_HASH')[0] + 8,
    }
    expected = hash_snapshot(android_data, False)
    for label, split in splits.items():
        scattered, _, spare = scatter_load_at(android_data, split)
        actual = hash_snapshot(scattered, True)
        assert actual['names'] == expected['names']
        assert actual['gnuhash'] == expected['gnuhash']
        print(f'android {label} crosses {split:#x}; spare phdr #{spare}; '
              'all symbols/GNU hash lookups match')

    heading('Conflicts reach direct reads, dynamic parsing, and hash lookup')
    symbol = get_dynamic(ELFFile(BytesIO(aarch_data))).get_symbol(3)
    probe = ELFFile(BytesIO(aarch_data))
    dyn = get_dynamic(probe)
    strtab = dyn.get_table_offset('DT_STRTAB')[0]
    string_addr = strtab + int(symbol['st_name'])
    mutated, conflict_addr, first, second = add_conflicting_overlay(
        aarch_data, string_addr, len(symbol.name) + 1, 1)
    elf = ELFFile(BytesIO(mutated), virtual_address_view=True)
    show_error(f'direct read at {conflict_addr:#x} (#{first}/#{second})',
               lambda: elf.read_address(conflict_addr, 1))
    dyn2 = get_dynamic(elf)
    show_error('DynamicSegment string parse',
               lambda: dyn2.get_symbol(3).name)
    _, offset = dyn2.get_table_offset('DT_HASH')
    table = ELFHashTable(elf, offset, None, dyn2)
    show_error('ELF hash lookup',
               lambda: table.get_symbol('abort'))

    # A GNU-chain conflict is detected while following the bucket chain.
    probe = ELFFile(BytesIO(android_data), virtual_address_view=True)
    dyn = get_dynamic(probe)
    gnu_ptr, gnu_off = dyn.get_table_offset('DT_GNU_HASH')
    gnu = GNUHashTable(probe, gnu_off, dyn, start_vaddr=gnu_ptr)
    index = next(value for value in gnu.params['buckets']
                 if value >= gnu.params['symoffset'])
    name = dyn.get_symbol(index).name
    chain_addr = (
        gnu._chain_pos
        + (index - gnu.params['symoffset']) * gnu._wordsize
    )
    mutated, _, _, _ = add_conflicting_overlay(
        android_data, chain_addr, gnu._wordsize, 0)
    elf = ELFFile(BytesIO(mutated), virtual_address_view=True)
    dyn2 = get_dynamic(elf)
    ptr, offset = dyn2.get_table_offset('DT_GNU_HASH')
    table = GNUHashTable(elf, offset, dyn2, start_vaddr=ptr)
    show_error(f'GNU hash lookup for {name!r}',
               lambda: table.get_symbol(name))


def main(argv: list[str]) -> int:
    aarch64_path = Path(argv[1]) if len(argv) > 1 else \
        ROOT / 'test/testfiles_for_unittests/aarch64_super_stripped.elf'
    android_path = Path(argv[2]) if len(argv) > 2 else \
        ROOT / 'test/testfiles_for_unittests/android_dyntags.so.elf'

    synthetic_demo()
    memory_demo()
    fixture_demo(aarch64_path, android_path)
    print('\nAll virtual-address-view demonstrations passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
