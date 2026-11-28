import os
import struct
import unittest
from io import BytesIO

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import NoteSection
from elftools.elf.segments import NoteSegment


SHT_NOTE = 7
PT_NOTE = 4


def _align_up(value, alignment):
    return (value + alignment - 1) & ~(alignment - 1)


def build_note(name, n_type, desc, name_terminator=True):
    """ Serialize one ELF note, with the usual 4-byte name/desc padding. """
    name_bytes = name + b'\x00' if name else b''
    if name and not name_terminator:
        name_bytes = name
    body = struct.pack('<III', len(name_bytes), len(desc), n_type)
    body += name_bytes + b'\x00' * (_align_up(len(name_bytes), 4) - len(name_bytes))
    body += desc + b'\x00' * (_align_up(len(desc), 4) - len(desc))
    return body


def build_elf(notes, sections, segments):
    """ Build a minimal ELF64 with SHT_NOTE sections and PT_NOTE segments.

        *notes* is the raw note byte image. Entries in *sections* and
        *segments* are (offset, size) pairs relative to that image.
    """
    nsec = len(sections) + 1
    nseg = len(segments)
    phoff = 64 if nseg else 0
    shoff = 64 + 56 * nseg
    data_base = _align_up(shoff + 64 * nsec, 16)
    total = data_base + len(notes)

    buf = bytearray(total)
    buf[0:16] = b'\x7fELF\x02\x01\x01\x00' + b'\x00' * 8
    struct.pack_into(
        '<HHIQQQIHHHHHH', buf, 16,
        2, 62, 1, 0, phoff, shoff, 0,
        64, 56 if nseg else 0, nseg, 64, nsec, 0,
    )
    for i, (offset, size) in enumerate(segments):
        file_offset = data_base + offset
        struct.pack_into(
            '<IIQQQQQQ', buf, phoff + 56 * i,
            PT_NOTE, 4, file_offset, file_offset, file_offset,
            size, size, 4,
        )
    for i, (offset, size) in enumerate(sections, start=1):
        struct.pack_into(
            '<IIQQQQIIQQ', buf, shoff + 64 * i,
            0, SHT_NOTE, 0, 0, data_base + offset, size,
            0, 0, 4, 0,
        )
    buf[data_base:data_base + len(notes)] = notes
    return bytes(buf), data_base


def note_summary(note):
    return (note['n_name'], note['n_type'], note['n_descdata'], note['n_desc'])


class TestNotes(unittest.TestCase):
    def test_note_after_gnu_property_type_note(self):
        with ELFFile.load_from_path(os.path.join('test', 'testfiles_for_unittests', 'note_after_gnu_property', 'main.elf')) as elf:
            note_sections = [section for section in elf.iter_sections() if isinstance(section, NoteSection)]
            # There's only one note section in this file:
            self.assertEqual(len(note_sections), 1)
            notes = list(note_sections[0].iter_notes())
            # There are 2 notes in this section:
            self.assertEqual(len(notes), 2)
            # The first note is the GNU_PROPERTY_TYPE_0 note:
            self.assertEqual(notes[0].n_type, 'NT_GNU_PROPERTY_TYPE_0')
            # It should only have two Elf_Props (and not attempt to parse the note after it as Elf_Props):
            self.assertEqual(len(notes[0].n_desc), 2)

    def test_note_segment_with_8_byte_alignment(self):
        with ELFFile.load_from_path(os.path.join('test', 'testfiles_for_unittests', 'note_with_segment_padding', 'main.elf')) as elf:
            note_sections = [section for section in elf.iter_sections() if isinstance(section, NoteSection)]
            # There's only one note section in this file:
            self.assertEqual(len(note_sections), 1)
            notes = list(note_sections[0].iter_notes())
            # There's one note in this section:
            self.assertEqual(len(notes), 1)

    def test_note_tc3xx_blinky(self):
        with ELFFile.load_from_path(os.path.join('test', 'testfiles_for_unittests', 'note_tc3xxx_blinky.elf')) as elf:
            note_sections = [section for section in elf.iter_sections() if isinstance(section, NoteSection)]
            # There's only one note section in this file:
            self.assertEqual(len(note_sections), 1)
            notes = list(note_sections[0].iter_notes())
            # All 522 notes belong to Altium, whose type numbers are not GNU's.
            self.assertEqual(len(notes), 522)
            self.assertTrue(all(isinstance(note.n_type, int) for note in notes))


class TestWholeFileNotes(unittest.TestCase):
    def test_core_notes_come_from_the_segment(self):
        path = os.path.join('test', 'testfiles_for_unittests', 'core_linux64.elf')
        with ELFFile.load_from_path(path) as elf:
            # A Linux core dump has no section headers at all.
            self.assertEqual(elf.num_sections(), 0)
            notes = list(elf.iter_notes())
            self.assertEqual(len(notes), 7)

            segment = next(iter(elf.iter_segments(type='PT_NOTE')))
            segment_notes = list(segment.iter_notes())
            self.assertEqual(len(segment_notes), len(notes))
            for note, from_segment in zip(notes, segment_notes):
                self.assertEqual(note_summary(note), note_summary(from_segment))

            for note in notes:
                self.assertEqual(note['n_section_indices'], ())
                self.assertEqual(note['n_segment_indices'], (0,))

            offsets = [note['n_offset'] for note in notes]
            self.assertEqual(offsets, sorted(offsets))
            # The record extent ends after the descriptor's alignment padding.
            self.assertEqual(notes[-1]['n_offset'] + notes[-1]['n_size'],
                             segment['p_offset'] + segment['p_filesz'])

    def test_section_and_segment_sources_are_merged(self):
        path = os.path.join('test', 'testfiles_for_unittests',
                            'note_after_gnu_property', 'main.elf')
        with ELFFile.load_from_path(path) as elf:
            section = next(elf.iter_sections(type='SHT_NOTE'))
            segment = next(elf.iter_segments(type='PT_NOTE'))
            section_notes = list(section.iter_notes())
            segment_notes = list(segment.iter_notes())
            self.assertEqual(len(section_notes), 2)
            self.assertEqual(len(segment_notes), 2)

            notes = list(elf.iter_notes())
            self.assertEqual(len(notes), 2)
            for note, from_section, from_segment in zip(
                    notes, section_notes, segment_notes):
                # All three entry points describe the same record identically.
                self.assertEqual(note_summary(note), note_summary(from_section))
                self.assertEqual(note_summary(note), note_summary(from_segment))
                self.assertEqual(note['n_section_indices'], (24,))
                self.assertEqual(note['n_segment_indices'], (4,))

    def test_section_and_segment_padding_extent(self):
        path = os.path.join('test', 'testfiles_for_unittests',
                            'note_with_segment_padding', 'main.elf')
        with ELFFile.load_from_path(path) as elf:
            notes = list(elf.iter_notes())
            self.assertEqual(len(notes), 1)
            note = notes[0]
            # The name is padded to 4 bytes even though the segment is 8-byte
            # aligned; the 4 trailing zero bytes are not a second record.
            self.assertEqual(note['n_size'], 20)
            self.assertEqual(note['n_section_indices'], (24,))
            self.assertEqual(note['n_segment_indices'], (4,))

    def test_stream_position_is_restored_and_iterators_interleave(self):
        path = os.path.join('test', 'testfiles_for_unittests',
                            'note_after_gnu_property', 'main.elf')
        with ELFFile.load_from_path(path) as elf:
            first = elf.iter_notes()
            second = elf.iter_notes()

            elf.stream.seek(3)
            note_a = next(first)
            self.assertEqual(elf.stream.tell(), 3)
            note_b = next(second)
            self.assertEqual(elf.stream.tell(), 3)
            note_c = next(first)
            self.assertEqual(elf.stream.tell(), 3)

            self.assertEqual(note_summary(note_a), note_summary(note_b))
            self.assertNotEqual(note_a['n_offset'], note_c['n_offset'])

            # Exhaustion and errors leave the stream where the caller left it.
            third = elf.iter_notes()
            with self.assertRaises(StopIteration):
                for _ in range(3):
                    next(third)
            self.assertEqual(elf.stream.tell(), 3)

    def test_same_content_at_two_offsets_is_two_records(self):
        record = build_note(b'GNU', 3, b'0123456789abcdef')
        notes = record + record
        data, _ = build_elf(notes, [(0, len(notes))], [])
        elf = ELFFile(BytesIO(data))
        found = list(elf.iter_notes())
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0]['n_offset'], found[1]['n_offset'] - len(record))
        self.assertEqual(note_summary(found[0]), note_summary(found[1]))

    def test_incomplete_record_in_one_declaration_is_not_a_source(self):
        # The record spans [0, 24). The second declaration ends inside it, so
        # it cannot read a complete record and must not be listed as a source.
        record = build_note(b'GNU', 3, b'01234567')
        self.assertEqual(len(record), 24)
        data, _ = build_elf(record, [(0, 20)], [(0, 24)])
        elf = ELFFile(BytesIO(data))
        found = list(elf.iter_notes())
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['n_size'], 24)
        self.assertEqual(found[0]['n_section_indices'], ())
        self.assertEqual(found[0]['n_segment_indices'], (0,))
        # The section entry point agrees that it holds no complete record.
        self.assertEqual(list(elf.get_section(1).iter_notes()), [])

    def test_conflicting_pair_is_withheld(self):
        # A 24-byte record holds [0, 24). Another SHT_NOTE section starts 12
        # bytes in and reads a different, 16-byte record starting there.
        record = build_note(b'GNU', 3, b'01234567')
        self.assertEqual(len(record), 24)
        # Overwrite the first 12 descriptor bytes with a header-shaped note
        # (namesz=4, descsz=0) that needs 4 more bytes for its name.
        notes = record[:12] + struct.pack('<III', 4, 0, 0) + b'\x00' * 4
        self.assertEqual(len(notes), 28)
        data, base = build_elf(notes, [(0, 24), (12, 16)], [])
        elf = ELFFile(BytesIO(data))

        with self.assertRaises(ELFError) as raised:
            list(elf.iter_notes())
        message = str(raised.exception)
        self.assertIn(f'[{base:#x}, {base + 24:#x})', message)
        self.assertIn(f'[{base + 12:#x}, {base + 28:#x})', message)

        # Position is restored even when the iteration raises.
        elf.stream.seek(5)
        with self.assertRaises(ELFError):
            list(elf.iter_notes())
        self.assertEqual(elf.stream.tell(), 5)

    def test_conflict_withholds_both_but_delivers_earlier_records(self):
        earlier = build_note(b'GNU', 3, b'01234567')
        later = build_note(b'GNU', 3, b'76543210')
        conflict = later[:12] + struct.pack('<III', 4, 0, 0) + b'\x00' * 4
        notes = earlier + conflict
        # SHT_NOTE #1 covers only the earlier record; SHT_NOTE #2 and the
        # PT_NOTE segment disagree about the record that follows it.
        data, base = build_elf(
            notes, [(0, 24), (24, 28)], [(36, 16)])
        elf = ELFFile(BytesIO(data))

        collected = []
        with self.assertRaises(ELFError) as raised:
            for note in elf.iter_notes():
                collected.append(note)
        # The earlier record is delivered; the conflicting pair is not.
        self.assertEqual(len(collected), 1)
        self.assertEqual(collected[0]['n_offset'], base)
        self.assertEqual(collected[0]['n_descdata'], b'01234567')
        message = str(raised.exception)
        self.assertIn(f'[{base + 24:#x}, {base + 48:#x})', message)
        self.assertIn(f'[{base + 36:#x}, {base + 52:#x})', message)

    def test_no_overlap_when_identical_ranges_merge(self):
        record = build_note(b'GNU', 3, b'01234567')
        data, _ = build_elf(record, [(0, 24)], [(0, 24)])
        elf = ELFFile(BytesIO(data))
        notes = list(elf.iter_notes())
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]['n_section_indices'], (1,))
        self.assertEqual(notes[0]['n_segment_indices'], (0,))


if __name__ == '__main__':
    unittest.main()
