#-------------------------------------------------------------------------------
# elftools: elf/notes.py
#
# ELF notes
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING

from ..common.exceptions import ELFError
from ..common.utils import bytes2str, roundup, struct_parse
from ..construct import CString
from .enums import ENUM_ANDROID_NOTE_N_TYPE, ENUM_CORE_NOTE_N_TYPE, ENUM_NOTE_N_TYPE

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..construct.lib.container import Container
    from .elffile import ELFFile


# Note type numbers have meaning only within their owner's namespace.
_NOTE_TYPE_NAMES = {
    owner: {value: name for name, value in enum.items() if name != '_default_'}
    for owner, enum in (
        ('GNU', ENUM_NOTE_N_TYPE),
        ('Android', ENUM_ANDROID_NOTE_N_TYPE),
    )
}
_CORE_NOTE_TYPE_NAMES = {
    value: name for name, value in ENUM_CORE_NOTE_N_TYPE.items() if name != '_default_'
}


def _nhdr_size(elffile: ELFFile) -> int:
    return int(elffile.structs.Elf_Nhdr.sizeof())


def parse_note_header(elffile: ELFFile, offset: int) -> Container:
    """ Parse just the fixed-size header of a note at *offset*.
    """
    note: Container = struct_parse(
        elffile.structs.Elf_Nhdr,
        elffile.stream,
        stream_pos=offset)
    return note


def iter_note_ranges(
    elffile: ELFFile, offset: int, size: int
) -> Iterator[tuple[int, int]]:
    """ Yield the [start, end) file offsets of complete notes in a
        section or segment.

        A trailing byte range too short to hold a complete note (including
        the alignment padding of its name and descriptor) is ignored.
    """
    end = offset + size
    nhdr_size = _nhdr_size(elffile)
    while offset + nhdr_size <= end:
        saved_pos = elffile.stream.tell()
        try:
            note = parse_note_header(elffile, offset)
        finally:
            elffile.stream.seek(saved_pos)
        disk_namesz = roundup(note['n_namesz'], 2)
        disk_descsz = roundup(note['n_descsz'], 2)
        note_end = offset + nhdr_size + disk_namesz + disk_descsz
        if note_end > end:
            break
        yield offset, note_end
        offset = note_end


def _decode_note(
    elffile: ELFFile,
    note: Container,
    desc_data: bytes,
) -> None:
    """ Fill in the owner-aware n_type and the decoded n_desc.
    """
    note_types = _NOTE_TYPE_NAMES.get(note['n_name'], {})
    if note['n_name'] == 'CORE' and elffile['e_type'] == 'ET_CORE':
        note_types = _CORE_NOTE_TYPE_NAMES
    note['n_type'] = note_types.get(note['n_type'], note['n_type'])

    note['n_descdata'] = desc_data
    # Structured decoders must stay within this descriptor, even when its
    # contents are malformed and more bytes follow in the file.
    if note['n_type'] == 'NT_GNU_ABI_TAG':
        note['n_desc'] = struct_parse(elffile.structs.Elf_abi,
                                      BytesIO(desc_data))
    elif note['n_type'] == 'NT_GNU_BUILD_ID':
        note['n_desc'] = bytes(desc_data).hex()
    elif note['n_type'] == 'NT_GNU_GOLD_VERSION':
        note['n_desc'] = bytes2str(desc_data)
    elif note['n_type'] == 'NT_PRPSINFO':
        note['n_desc'] = struct_parse(elffile.structs.Elf_Prpsinfo,
                                      BytesIO(desc_data))
    elif note['n_type'] == 'NT_FILE':
        note['n_desc'] = struct_parse(elffile.structs.Elf_Nt_File,
                                      BytesIO(desc_data))
    elif note['n_type'] == 'NT_GNU_PROPERTY_TYPE_0':
        off = 0
        desc_stream = BytesIO(desc_data)
        props: list[Container] = []
        while off < len(desc_data):
            p: Container = struct_parse(elffile.structs.Elf_Prop, desc_stream, off)
            off += roundup(p.pr_datasz + 8, 2 if elffile.elfclass == 32 else 3)
            props.append(p)
        note['n_desc'] = props
    else:
        note['n_desc'] = desc_data


def read_note(
    elffile: ELFFile,
    offset: int,
    end: int,
) -> Container | None:
    """ Read and decode the complete note starting at *offset*.

        *end* is the exclusive end of the declaring section or segment; a
        note that does not fit in it is not returned. Returns None when no
        complete note could be read.
    """
    nhdr_size = _nhdr_size(elffile)
    if offset + nhdr_size > end:
        return None
    note = parse_note_header(elffile, offset)
    disk_namesz = roundup(note['n_namesz'], 2)
    disk_descsz = roundup(note['n_descsz'], 2)
    note_end = offset + nhdr_size + disk_namesz + disk_descsz
    # Validate the whole note, including padding, before reading its body.
    if note_end > end:
        return None

    name_data = elffile.stream.read(disk_namesz)
    if len(name_data) != disk_namesz:
        return None
    if note['n_namesz']:
        note['n_name'] = bytes2str(CString('').parse(name_data))
    else:
        note['n_name'] = None

    desc_data = elffile.stream.read(disk_descsz)
    if len(desc_data) != disk_descsz:
        return None
    desc_data = desc_data[:note['n_descsz']]

    _decode_note(elffile, note, desc_data)
    note['n_offset'] = offset
    note['n_size'] = note_end - offset
    return note


def iter_notes(elffile: ELFFile, offset: int, size: int) -> Iterator[Container]:
    """ Yield complete notes within a section or segment.

        n_type is a symbolic name for known types in the owner's namespace,
        or the numeric type for unknown types and owners.

        The stream position is restored after every call into this iterator,
        so iterators over the same stream can be advanced in any order.
    """
    end = offset + size
    nhdr_size = _nhdr_size(elffile)
    # Note: a note's name and data are 4-byte aligned, but it's possible there's
    # additional padding at the end to satisfy the alignment requirement of the segment.
    while offset + nhdr_size <= end:
        saved_pos = elffile.stream.tell()
        try:
            note = read_note(elffile, offset, end)
        finally:
            elffile.stream.seek(saved_pos)
        if note is None:
            break
        offset = note['n_offset'] + note['n_size']
        yield note


def _iter_note_declarations(
    elffile: ELFFile,
) -> Iterator[tuple[bool, int, int, int]]:
    """ Yield (is_section, index, offset, size) for every note declaration.
    """
    for index in range(elffile.num_sections()):
        header = elffile._get_section_header(index)
        if header['sh_type'] == 'SHT_NOTE':
            yield True, index, header['sh_offset'], header['sh_size']
    for index in range(elffile.num_segments()):
        header = elffile._get_segment_header(index)
        if header['p_type'] == 'PT_NOTE':
            yield False, index, header['p_offset'], header['p_filesz']


def _build_note_index(
    elffile: ELFFile,
) -> tuple[
    list[tuple[int, int, tuple[int, ...], tuple[int, ...]]],
    dict[int, tuple[tuple[int, int], tuple[int, int]]],
]:
    """ Index every complete note, reading only headers.

        Returns (entries, conflicts). Each entry is
        (start, end, section_indices, segment_indices), sorted by file
        offset. Identical ranges declared by several sections/segments are
        merged into one entry. Two complete records whose ranges intersect
        but whose bounds differ cannot both be trusted: both of their
        positions are mapped in *conflicts* to the two ranges, so the
        iterator can withhold the pair and raise.
    """
    ranges: dict[tuple[int, int], tuple[set[int], set[int]]] = {}
    for is_section, index, offset, size in _iter_note_declarations(elffile):
        for start, end in iter_note_ranges(elffile, offset, size):
            sources = ranges.setdefault((start, end), (set(), set()))
            sources[0 if is_section else 1].add(index)

    index = [
        (start, end, tuple(sorted(sections)), tuple(sorted(segments)))
        for (start, end), (sections, segments) in ranges.items()
    ]
    index.sort(key=lambda entry: (entry[0], entry[1]))

    # Identical ranges were merged above, so any remaining overlap involves
    # two records with different bounds. Track the record that ends last
    # among those started so far: if the current record starts before that
    # end, the two intersect. Checking against the furthest-reaching record
    # sees every overlap, because all earlier records end no later than it.
    conflicts: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
    furthest_pos = 0
    for pos in range(1, len(index)):
        other = index[furthest_pos]
        if index[pos][0] < other[1]:
            pair = ((other[0], other[1]), (index[pos][0], index[pos][1]))
            conflicts.setdefault(furthest_pos, pair)
            conflicts.setdefault(pos, pair)
        if index[pos][1] > other[1]:
            furthest_pos = pos
    return index, conflicts


def iter_all_notes(elffile: ELFFile) -> Iterator[Container]:
    """ Yield every complete note in the file, ordered by file offset.

        SHT_NOTE sections and PT_NOTE segments are both inspected. A record
        reached by several declarations is yielded once, with all of the
        section and segment indices it was read from.

        Note headers are scanned when the first record is requested; each
        name and descriptor body is read and decoded only when its record is
        yielded. The stream position is restored after every call into this
        iterator. If two records intersect with different bounds, ELFError
        naming both ranges is raised when the first of them is reached;
        neither is yielded, but records ordered before them still are.
    """
    note_index: list[tuple[int, int, tuple[int, ...], tuple[int, ...]]] | None = None
    conflicts: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
    position = 0
    while True:
        saved_pos = elffile.stream.tell()
        try:
            if note_index is None:
                note_index, conflicts = _build_note_index(elffile)
            if position >= len(note_index):
                return
            if position in conflicts:
                first, second = conflicts[position]
                raise ELFError(
                    'Overlapping ELF note records with different bounds: '
                    f'[{first[0]:#x}, {first[1]:#x}) and '
                    f'[{second[0]:#x}, {second[1]:#x})')
            start, end, section_indices, segment_indices = note_index[position]
            position += 1
            note = read_note(elffile, start, end)
        finally:
            elffile.stream.seek(saved_pos)
        if note is None:
            continue
        note['n_section_indices'] = section_indices
        note['n_segment_indices'] = segment_indices
        # Convenience aliases without the note-field prefix.
        note['section_indices'] = section_indices
        note['segment_indices'] = segment_indices
        yield note
