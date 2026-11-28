#-------------------------------------------------------------------------------
# elftools tests
#
# Builder for small but complete ELF/DWARF fixtures used by the trusted DWARF
# session tests.
#
# This code is in the public domain
#-------------------------------------------------------------------------------
"""Synthetic ELF+DWARF fixtures for trusted-session tests.

The checked-in corpus (debuglink, test_gnudebugaltlink*, test_debugsup*) gives
us real-world link sections but cannot express multi-hop chains, diamonds,
cycles, or two objects with identical CU/DIE offsets. These helpers build
just enough ELF32/ELF64 little-endian plus DWARF v4 to cover those cases.

The builder never touches the filesystem: callers get bytes and decide how to
expose them to a session (in-memory fetcher, temp directory, ...).
"""
from __future__ import annotations

import struct


def _uleb(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7f
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


# Entity reference forms a fixture attribute may use.
FORM_STRP = 'DW_FORM_strp'
FORM_REF4 = 'DW_FORM_ref4'
FORM_DATA1 = 'DW_FORM_data1'
FORM_ADDR = 'DW_FORM_addr'
FORM_STRING = 'DW_FORM_string'
FORM_REF_ADDR = 'DW_FORM_ref_addr'
FORM_REF_UDATA = 'DW_FORM_ref_udata'
FORM_GNU_STRP_ALT = 'DW_FORM_GNU_strp_alt'
FORM_GNU_REF_ALT = 'DW_FORM_GNU_ref_alt'
FORM_STRP_SUP = 'DW_FORM_strp_sup'
FORM_REF_SUP4 = 'DW_FORM_ref_sup4'

# DW_FORM codes (GNU extensions included).
_FORM_CODES = {
    FORM_ADDR: 0x01,
    FORM_DATA1: 0x0b,
    FORM_STRING: 0x08,
    FORM_REF4: 0x13,
    FORM_STRP: 0x0e,
    FORM_REF_UDATA: 0x15,
    FORM_REF_ADDR: 0x10,
    FORM_GNU_STRP_ALT: 0x1f21,
    FORM_GNU_REF_ALT: 0x1f20,
    FORM_STRP_SUP: 0x1d,
    FORM_REF_SUP4: 0x1c,
}

_TAGS = {
    'DW_TAG_compile_unit': 0x11,
    'DW_TAG_partial_unit': 0x3c,
    'DW_TAG_subprogram': 0x2e,
    'DW_TAG_typedef': 0x16,
    'DW_TAG_base_type': 0x24,
    'DW_TAG_structure_type': 0x13,
    'DW_TAG_imported_unit': 0x3d,
}


class DieSpec:
    """One DIE to emit, with attributes in emission order."""

    def __init__(self, tag: str, attrs=None, children=None,
                 referenced_here: bool = False):
        self.tag = tag
        # List of (attribute name code, form, value). Values are encoded by
        # the builder according to the form.
        self.attrs: list[tuple[int, str, object]] = list(attrs or [])
        self.children: list[DieSpec] = list(children or [])
        self.referenced_here = referenced_here


class CuSpec:
    """One compile unit with a single top-level DIE tree."""

    def __init__(self, top: DieSpec):
        self.top = top


def _attr_spec(die: DieSpec):
    """Convert (name, form, value) tuples to abbreviation attribute specs."""
    return [(tag, _FORM_CODES[form]) for tag, form, _value in die.attrs]


class _AbbrevTable:
    def __init__(self) -> None:
        self._entries: list[tuple[int, DieSpec]] = []

    def code_for(self, die: DieSpec) -> int:
        spec = _attr_spec(die)
        for code, existing in self._entries:
            if existing.tag == die.tag and _attr_spec(existing) == spec:
                return code
        code = len(self._entries) + 1
        self._entries.append((code, die))
        return code

    def encode(self) -> bytes:
        out = bytearray()
        for code, die in self._entries:
            out += _uleb(code)
            out += _uleb(_TAGS[die.tag])
            out.append(1 if die.children else 0)
            for tag, form_code in _attr_spec(die):
                out += _uleb(tag)
                out += _uleb(form_code)
            out += b'\x00\x00'
        out += b'\x00'
        return bytes(out)


def _address_size_value(form: str, value: object) -> bytes:
    if form == FORM_ADDR:
        return struct.pack('<Q', int(value))
    if form == FORM_DATA1:
        return struct.pack('<B', int(value))
    if form == FORM_REF4:
        return struct.pack('<I', int(value))
    if form == FORM_REF_ADDR:
        return struct.pack('<I', int(value))
    if form == FORM_REF_UDATA:
        return _uleb(int(value))
    if form == FORM_STRP:
        return struct.pack('<I', int(value))
    if form in (FORM_GNU_STRP_ALT, FORM_GNU_REF_ALT, FORM_STRP_SUP):
        return struct.pack('<I', int(value))
    if form == FORM_REF_SUP4:
        return struct.pack('<I', int(value))
    if form == FORM_STRING:
        return bytes(value) + b'\x00'
    raise ValueError(f'unsupported form {form}')


class DwarfSpec:
    """A whole .debug_info payload plus its .debug_str and .debug_abbrev."""

    def __init__(self, cus: list[CuSpec], strings: bytes = b'',
                 debug_line_str: bytes = b''):
        self.cus = cus
        self.strings = strings
        self.debug_line_str = debug_line_str


def build_dwarf_sections(spec: DwarfSpec) -> dict[str, bytes]:
    """Return {'.debug_info': bytes, '.debug_abbrev': ..., '.debug_str': ...}."""
    abbrev = _AbbrevTable()
    info = bytearray()
    for cu in spec.cus:
        body = bytearray()
        _emit_die(body, cu.top, abbrev)
        body += b'\x00'  # CU terminator DIE
        # DWARF v4 CU header: unit_length, version, abbrev offset, addr size.
        info += struct.pack('<IHIB', 7 + len(body), 4, 0, 8)
        info += body

    sections = {
        '.debug_info': bytes(info),
        '.debug_abbrev': abbrev.encode(),
    }
    if spec.strings:
        sections['.debug_str'] = spec.strings
    if spec.debug_line_str:
        sections['.debug_line_str'] = spec.debug_line_str
    return sections


def _emit_die(out: bytearray, die: DieSpec, abbrev: _AbbrevTable) -> None:
    out += _uleb(abbrev.code_for(die))
    for _tag, form, value in die.attrs:
        out += _address_size_value(form, value)
    if die.children:
        for child in die.children:
            _emit_die(out, child, abbrev)
        out += b'\x00'


def section_size(sections: dict[str, bytes], name: str) -> int:
    return len(sections.get(name, b''))


#-------------------------------------------------------------------------------
# ELF container
#-------------------------------------------------------------------------------

def _align(value: int, alignment: int = 8) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def build_elf64(
    sections: dict[str, bytes],
    *,
    e_type: int = 2,          # ET_EXEC
    e_machine: int = 62,      # EM_X86_64
    entry: int = 0,
) -> bytes:
    """Build a minimal section-only ELF64 little-endian file.

    Sections are emitted in the given order after the ELF header and an empty
    program header table. A `.shstrtab` is appended automatically.
    """
    names = list(sections)
    if '.shstrtab' not in sections:
        names.append('.shstrtab')
    shstr = bytearray(b'\x00')
    name_offsets: dict[str, int] = {}
    for name in names:
        name_offsets[name] = len(shstr)
        shstr += name.encode() + b'\x00'
    sections = dict(sections)
    sections['.shstrtab'] = bytes(shstr)

    ehdr_size = 64
    shdr_size = 64
    data = bytearray(ehdr_size)
    # Layout: contents first, then section header table at the end.
    contents_offset: dict[str, int] = {}
    cursor = ehdr_size
    for name in names:
        cursor = _align(cursor)
        contents_offset[name] = cursor
        data += b'\x00' * (cursor - len(data))
        data += sections[name]
        cursor = len(data)

    cursor = _align(cursor)
    shoff = cursor
    shnum = len(names) + 1  # plus the null section
    shstrndx = names.index('.shstrtab') + 1
    data += b'\x00' * (shoff - len(data))

    # Section header 0: all zero.
    data += b'\x00' * shdr_size
    for name in names:
        sh_name = name_offsets[name]
        sh_type = 1  # SHT_PROGBITS
        sh_addr = 0
        sh_offset = contents_offset[name]
        sh_size = len(sections[name])
        data += struct.pack(
            '<IIQQQQIIQQ',
            sh_name, sh_type, 0, sh_addr, sh_offset, sh_size, 0, 0, 1, 0)

    struct.pack_into(
        '<16sHHIQQQIHHHHHH', data, 0,
        b'\x7fELF' + bytes([2, 1, 1, 0]) + b'\x00' * 8,
        e_type, e_machine, 1, entry, 0, shoff, 0,
        ehdr_size, 56, 0, shdr_size, shnum, shstrndx,
    )
    return bytes(data)


#-------------------------------------------------------------------------------
# Link sections
#-------------------------------------------------------------------------------

def gnu_debuglink(name: str, crc: int) -> bytes:
    raw = name.encode() + b'\x00'
    padding = 3 - len(name) % 4
    return raw + b'\x00' * padding + struct.pack('<I', crc)


def gnu_debugaltlink(name: str, build_id: bytes) -> bytes:
    return name.encode() + b'\x00' + build_id


def debug_sup(name: str, is_supplementary: int = 0) -> bytes:
    return struct.pack('<HB', 5, is_supplementary) + name.encode() + b'\x00'


def crc32(data: bytes) -> int:
    import binascii
    return binascii.crc32(data) & 0xffffffff
