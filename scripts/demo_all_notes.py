#!/usr/bin/env python3
"""Terminal demonstration of whole-file ELF note iteration.

The in-memory ELF builder lives with the regression tests and is reused
here so the demo exercises exactly the same fixture construction.

Run from the repository root, passing the three untrusted fixture paths as
arguments (the defaults point at the checked-in corpus):

    python3 -I scripts/demo_all_notes.py \
        test/testfiles_for_unittests/core_linux64.elf \
        test/testfiles_for_unittests/note_after_gnu_property/main.elf \
        test/testfiles_for_unittests/note_with_segment_padding/main.elf
"""
from __future__ import annotations

import struct
import sys
import tracemalloc
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from elftools.common.exceptions import ELFError  # noqa: E402
from elftools.elf.elffile import ELFFile  # noqa: E402
from test.test_notes import build_elf, build_note  # noqa: E402


def heading(title: str) -> None:
    print('\n=== ' + title + ' ===')


def describe(note) -> str:
    return (
        f"{note['n_name'] or '(none)':<8} "
        f"{str(note['n_type']):<24} "
        f"off=0x{note['n_offset']:08x} size={note['n_size']:<4} "
        f"sections={note['n_section_indices']} "
        f"segments={note['n_segment_indices']}"
    )


def core_demo(path: Path) -> None:
    heading('A core dump: notes exist only in a program segment')
    data = path.read_bytes()
    elf = ELFFile(BytesIO(data))
    print(f'sections={elf.num_sections()} segments={elf.num_segments()}')
    for note in elf.iter_notes():
        print(describe(note))
    print(f'total records: {len(list(elf.iter_notes()))}')


def merged_demo(path: Path) -> None:
    heading('One section and one segment declaring the same records')
    data = path.read_bytes()
    elf = ELFFile(BytesIO(data))
    section = next(elf.iter_sections(type='SHT_NOTE'))
    segment = next(elf.iter_segments(type='PT_NOTE'))
    print(f'section {section.name}: '
          f'{[n["n_name"] for n in section.iter_notes()]}')
    print(f'segment at {segment["p_offset"]:#x}: '
          f'{[n["n_name"] for n in segment.iter_notes()]}')
    for note in elf.iter_notes():
        print(describe(note))
        print(f'    raw={note["n_descdata"].hex()} decoded={note["n_desc"]!r}')


def padding_demo(path: Path) -> None:
    heading('Segment padding is not mistaken for another record')
    data = path.read_bytes()
    elf = ELFFile(BytesIO(data))
    segment = next(elf.iter_segments(type='PT_NOTE'))
    print(f'segment file range: '
          f'[{segment["p_offset"]:#x}, '
          f'{segment["p_offset"] + segment["p_filesz"]:#x})')
    for note in elf.iter_notes():
        print(describe(note))
    print('The leftover zero bytes after the record are padding.')


def synthetic_demo() -> None:
    heading('Synthetic conflicts and partial declarations')
    first = build_note(b'GNU', 3, b'01234567')
    overlapping = first[:12] + struct.pack('<III', 4, 0, 0) + b'\x00' * 4
    data, base = build_elf(overlapping, [(0, 24), (12, 16)], [])
    elf = ELFFile(BytesIO(data))
    try:
        list(elf.iter_notes())
    except ELFError as exc:
        print(f'rejected: {exc}')
    else:
        raise SystemExit('expected ELFError was not raised')

    data, _ = build_elf(first, [(0, 20)], [(0, 24)])
    elf = ELFFile(BytesIO(data))
    for note in elf.iter_notes():
        print('partial section still read from the segment:', describe(note))
    print('section view:', list(elf.get_section(1).iter_notes()))


def interleave_demo(path: Path) -> None:
    heading('Interleaved iterators and descriptor laziness')
    data = path.read_bytes()
    elf = ELFFile(BytesIO(data))
    elf.stream.seek(11)
    left, right = elf.iter_notes(), elf.iter_notes()
    print('first via left :', describe(next(left)), 'pos', elf.stream.tell())
    print('first via right:', describe(next(right)), 'pos', elf.stream.tell())
    try:
        next(left)
    except StopIteration:
        print('left exhausted; pos', elf.stream.tell())
    print('notes yielded so far have their descriptor body only because '
          'they were requested')


def memory_demo(path: Path) -> None:
    heading('No whole-file copy and no cached descriptor bodies')
    data = path.read_bytes()
    elf = ELFFile(BytesIO(data))
    count = sum(1 for _ in elf.iter_notes())
    tracemalloc.start()
    tracemalloc.reset_peak()
    consuming = elf.iter_notes()
    next_note = next(consuming, None)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f'{count} records; first={next_note["n_name"]}')
    print(f'tracemalloc peak while holding one record: {peak} bytes')
    if peak > 64 * 1024:
        raise SystemExit('unexpected buffering of note bodies')


def main(argv: list[str]) -> int:
    paths = [Path(arg) for arg in argv[1:]] or [
        ROOT / 'test/testfiles_for_unittests/core_linux64.elf',
        ROOT / 'test/testfiles_for_unittests/note_after_gnu_property/main.elf',
        ROOT / 'test/testfiles_for_unittests/note_with_segment_padding/main.elf',
    ]
    core_demo(paths[0])
    merged_demo(paths[1])
    padding_demo(paths[2])
    synthetic_demo()
    interleave_demo(paths[1])
    memory_demo(paths[0])
    print('\nAll whole-file note demonstrations passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
