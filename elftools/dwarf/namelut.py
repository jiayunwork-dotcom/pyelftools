#-------------------------------------------------------------------------------
# elftools: dwarf/namelut.py
#
# DWARF pubtypes/pubnames section decoding (.debug_pubtypes, .debug_pubnames)
# and DWARF v5 name index decoding (.debug_names)
#
# Vijay Ramasami (rvijayc@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

import io
from collections.abc import Mapping
from functools import cached_property
from typing import IO, TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar, overload

from ..common.exceptions import DWARFError
from ..common.utils import parse_cstring_from_stream, struct_parse
from ..construct import ConstructError, CString, If, Struct
from . import enums as e
from .structs import DWARFStructs

if TYPE_CHECKING:
    from collections.abc import ItemsView, Iterator

    from ..construct.lib.container import Container
    from .dwarfinfo import DWARFInfo

    _T = TypeVar("_T")


# DW_IDX_* values used by the .debug_names abbreviation declarations
_DW_IDX_compile_unit = 1
_DW_IDX_type_unit = 2
_DW_IDX_die_offset = 3

_TAG_NAME_BY_VALUE = {value: name for name, value in e.ENUM_DW_TAG.items()}
_FORM_NAME_BY_VALUE = {value: name for name, value in e.ENUM_DW_FORM.items()}


class NameLUTEntry(NamedTuple):
    cu_ofs: int
    die_ofs: int


class DebugNamesEntry(NamedTuple):
    """ A single entry of the DWARF v5 .debug_names name index.

        cu_ofs:
            Absolute offset of the compilation unit header in .debug_info.

        die_ofs:
            Absolute offset of the referenced DIE in .debug_info.

        tag:
            The DIE's tag, as a 'DW_TAG_*' string (e.g. 'DW_TAG_subprogram').

        DebugNamesEntry objects can be passed to
        DWARFInfo.get_DIE_from_lut_entry().
    """
    cu_ofs: int
    die_ofs: int
    tag: str


class NameLUT(Mapping[str, NameLUTEntry]):
    """
    A "Name LUT" holds any of the tables specified by .debug_pubtypes or
    .debug_pubnames sections. This is basically a dictionary where the key is
    the symbol name (either a public variable, function or a type), and the
    value is the tuple (cu_offset, die_offset) corresponding to the variable.
    The die_offset is an absolute offset (meaning, it can be used to search the
    CU by iterating until a match is obtained).

    An ordered dictionary is used to preserve the CU order (i.e, items are
    stored on a per-CU basis (as it was originally in the .debug_* section).

    Usage:

    The NameLUT walks and talks like a dictionary and hence it can be used as
    such. Some examples below:

    # get the pubnames (a NameLUT from DWARF info).
    pubnames = dwarf_info.get_pubnames()

    # lookup a variable.
    entry1 = pubnames["var_name1"]
    entry2 = pubnames.get("var_name2", default=<default_var>)
    print(entry2.cu_ofs)
    ...

    # iterate over items.
    for (name, entry) in pubnames.items():
      # do stuff with name, entry.cu_ofs, entry.die_ofs

    # iterate over items on a per-CU basis.
    import itertools
    for cu_ofs, item_list in itertools.groupby(pubnames.items(),
        key = lambda x: x[1].cu_ofs):
      # items are now grouped by cu_ofs.
      # item_list is an iterator yeilding NameLUTEntry'ies belonging
      # to cu_ofs.
      # We can parse the CU at cu_offset and use the parsed CU results
      # to parse the pubname DIEs in the CU listed by item_list.
      for item in item_list:
        # work with item which is part of the CU with cu_ofs.

    """

    def __init__(self, stream: IO[bytes], size: int, structs: DWARFStructs) -> None:
        self._stream = stream
        self._size = size
        self._structs = structs

    def get_entries(self) -> dict[str, NameLUTEntry]:
        """
        Returns the parsed NameLUT entries. The returned object is a dictionary
        with the symbol name as the key and NameLUTEntry(cu_ofs, die_ofs) as
        the value.

        This is useful when dealing with very large ELF files with millions of
        entries. The returned entries can be pickled to a file and restored by
        calling set_entries on subsequent loads.
        """
        return self._entries

    def set_entries(self, entries: dict[str, NameLUTEntry], cu_headers: list[Container]) -> None:
        """
        Set the NameLUT entries from an external source. The input is a
        dictionary with the symbol name as the key and NameLUTEntry(cu_ofs,
        die_ofs) as the value.

        This option is useful when dealing with very large ELF files with
        millions of entries. The entries can be parsed once and pickled to a
        file and can be restored via this function on subsequent loads.
        """
        self._entries = entries
        self._cu_headers = cu_headers

    def __len__(self) -> int:
        """
        Returns the number of entries in the NameLUT.
        """
        return len(self._entries)

    def __getitem__(self, name: str) -> NameLUTEntry:
        """
        Returns a namedtuple - NameLUTEntry(cu_ofs, die_ofs) - that corresponds
        to the given symbol name.
        """
        return self._entries[name]

    def __iter__(self) -> Iterator[str]:
        """
        Returns an iterator to the NameLUT dictionary.
        """
        return iter(self._entries)

    def items(self) -> ItemsView[str, NameLUTEntry]:
        """
        Returns the NameLUT dictionary items.
        """
        return self._entries.items()

    @overload
    def get(self, name: object) -> NameLUTEntry | None: ...
    @overload
    def get(self, name: object, default: _T) -> NameLUTEntry | _T: ...
    def get(self, name: object, default: _T | None = None) -> NameLUTEntry | _T | None:
        """
        Returns NameLUTEntry(cu_ofs, die_ofs) for the provided symbol name or
        None if the symbol does not exist in the corresponding section.
        """
        return self._entries.get(name, default)

    def get_cu_headers(self) -> list[Container]:
        """
        Returns all CU headers. Mainly required for readelf.
        """
        return self._cu_headers

    @cached_property
    def _entries(self) -> dict[str, NameLUTEntry]:
        return self.__entries[0]

    @cached_property
    def _cu_headers(self) -> list[Container]:
        return self.__entries[1]

    @cached_property
    def __entries(self) -> tuple[dict[str, NameLUTEntry], list[Container]]:
        """
        Parse the (name, cu_ofs, die_ofs) information from this section.
        """
        self._stream.seek(0)
        entries: dict[str, NameLUTEntry] = {}
        cu_headers: list[Container] = []
        offset = 0
        # According to 6.1.1. of DWARFv4, each set of names is terminated by
        # an offset field containing zero (and no following string). Because
        # of sequential parsing, every next entry may be that terminator.
        # So, field "name" is conditional.
        entry_struct = Struct("Dwarf_offset_name_pair",
                self._structs.Dwarf_offset('die_ofs'),
                If(lambda ctx: ctx['die_ofs'], CString('name')))

        # each run of this loop will fetch one CU worth of entries.
        while offset < self._size:

            # read the header for this CU.
            namelut_hdr = struct_parse(self._structs.Dwarf_nameLUT_header,
                    self._stream, offset)
            cu_headers.append(namelut_hdr)
            # compute the next offset.
            offset = (offset + namelut_hdr.unit_length +
                     self._structs.initial_length_field_size())

            # before inner loop, latch data that will be used in the inner
            # loop to avoid attribute access and other computation.
            hdr_cu_ofs = namelut_hdr.debug_info_offset

            # while die_ofs of the entry is non-zero (which indicates the end) ...
            while True:
                entry = struct_parse(entry_struct, self._stream)

                # if it is zero, this is the terminating record.
                if entry.die_ofs == 0:
                    break
                # add this entry to the look-up dictionary.
                entries[entry.name.decode('utf-8')] = NameLUTEntry(
                        cu_ofs = hdr_cu_ofs,
                        die_ofs = hdr_cu_ofs + entry.die_ofs)

        # return the entries parsed so far.
        return (entries, cu_headers)


class _SectionReader:
    """ Bounds-checked reader over a bytes object, up to a fixed end
        offset. Every access raises DWARFError if it would run past the
        end.
    """
    def __init__(self, data: bytes, end: int, little_endian: bool) -> None:
        self._data = data
        self._end = end
        self._byteorder: Literal['little', 'big'] = (
            'little' if little_endian else 'big')
        self.pos = 0

    def require(self, size: int) -> None:
        if self.pos < 0 or self.pos + size > self._end:
            raise DWARFError(
                '.debug_names entry runs past the end of its contribution')

    def uint(self, size: int) -> int:
        self.require(size)
        value = int.from_bytes(
            self._data[self.pos:self.pos + size], self._byteorder)
        self.pos += size
        return value

    def u8(self) -> int:
        return self.uint(1)

    def u16(self) -> int:
        return self.uint(2)

    def u32(self) -> int:
        return self.uint(4)

    def u64(self) -> int:
        return self.uint(8)

    def uleb128(self) -> int:
        result = 0
        shift = 0
        while True:
            byte = self.u8()
            result |= (byte & 0x7f) << shift
            if byte & 0x80 == 0:
                return result
            shift += 7


class DebugNames(Mapping[str, list[DebugNamesEntry]]):
    """
    The DebugNames object represents the DWARF v5 .debug_names section. It
    behaves like a dictionary keyed by symbol name. Unlike NameLUT, each
    name maps to a *list* of DebugNamesEntry objects: the same name may be
    indexed several times, once per compilation unit. Entries are kept in
    their order of appearance in the section, while iteration (and keys())
    yields each distinct name only once.

    Names whose entries point at type units are not exposed: if all entries
    of a name refer to type units, the name is treated as if it were absent.

    The section is parsed completely the first time the object (or any of
    its dictionary methods) is read. Any corruption of the section data is
    reported by raising DWARFError, including corruption located after
    valid-looking data.

    Usage:

    debug_names = dwarf_info.get_debug_names()
    if debug_names:
        # all entries of a name (across compilation units)
        for entry in debug_names["func_name"]:
            cu_ofs, die_ofs, tag = entry
            die = dwarf_info.get_DIE_from_lut_entry(entry)

        # dictionary-style access
        print(len(debug_names))
        print(list(debug_names.keys()))
        for name, entry_list in debug_names.items():
            ...
        print(debug_names.get("missing") is None)
    """

    def __init__(
            self,
            stream: IO[bytes],
            size: int,
            dwarfinfo: DWARFInfo) -> None:
        self._stream = stream
        self._size = size
        self._dwarfinfo = dwarfinfo

    def get_entries(self) -> dict[str, list[DebugNamesEntry]]:
        """ Return the parsed entries as a dictionary mapping each name to
            the list of its entries, in section order.
        """
        return self._entries

    def iter_entries(self) -> Iterator[tuple[str, DebugNamesEntry]]:
        """ Yield (name, entry) pairs in the order in which they appear in
            the section.

            Unlike items(), whose value lists group all entries of a name
            together, entries of the same name show up at each of their
            positions (one per contribution/compilation unit).
        """
        return iter(self._flat_entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, name: str) -> list[DebugNamesEntry]:
        return self._entries[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def items(self) -> ItemsView[str, list[DebugNamesEntry]]:
        return self._entries.items()

    @overload
    def get(self, name: object) -> list[DebugNamesEntry] | None: ...
    @overload
    def get(self, name: object, default: _T) -> list[DebugNamesEntry] | _T: ...
    def get(self, name: object, default: _T | None = None
        ) -> list[DebugNamesEntry] | _T | None:
        return self._entries.get(name, default)

    #------ PRIVATE ------#

    @cached_property
    def _flat_entries(self) -> list[tuple[str, DebugNamesEntry]]:
        return self.__parsed[1]

    @cached_property
    def _entries(self) -> dict[str, list[DebugNamesEntry]]:
        return self.__parsed[0]

    @cached_property
    def __parsed(
            self
    ) -> tuple[dict[str, list[DebugNamesEntry]],
               list[tuple[str, DebugNamesEntry]]]:
        """ Parse the whole section, producing both the name->entries map
            and a flat list of (name, entry) pairs in section order.
        """
        self._stream.seek(0)
        data = self._stream.read(self._size)
        if len(data) != self._size:
            raise DWARFError(
                '.debug_names section is shorter than its declared size')

        entries: dict[str, list[DebugNamesEntry]] = {}
        flat_entries: list[tuple[str, DebugNamesEntry]] = []
        offset = 0
        while offset < len(data):
            offset = self._parse_contribution(
                data, offset, entries, flat_entries)
        return entries, flat_entries

    def _parse_contribution(
            self,
            data: bytes,
            start: int,
            entries: dict[str, list[DebugNamesEntry]],
            flat_entries: list[tuple[str, DebugNamesEntry]]) -> int:
        """ Parse one contribution beginning at 'start'; return the offset
            just past the contribution.
        """
        # The initial length field is the only field not bounded by the
        # (still unknown) contribution length.
        if start + 4 > len(data):
            raise DWARFError(
                "truncated unit length at the start of a .debug_names "
                "contribution")
        first = int.from_bytes(
            data[start:start + 4],
            'little' if self._dwarfinfo.config.little_endian else 'big')
        if first == 0xFFFFFFFF:
            if start + 12 > len(data):
                raise DWARFError(
                    'truncated 64-bit unit length of a .debug_names '
                    'contribution')
            dwarf_format = 64
            offset_size = 8
            length_field_size = 12
            unit_length = int.from_bytes(
                data[start + 4:start + 12],
                'little' if self._dwarfinfo.config.little_endian else 'big')
        elif first < 0xFFFFFF00:
            dwarf_format = 32
            offset_size = 4
            length_field_size = 4
            unit_length = first
        else:
            raise DWARFError(
                f'reserved initial length value {first:#x} in .debug_names')

        unit_end = start + length_field_size + unit_length
        if unit_end > len(data):
            raise DWARFError(
                '.debug_names contribution length runs past the end of the '
                'section')

        reader = _SectionReader(
            data, unit_end, self._dwarfinfo.config.little_endian)
        reader.pos = start + length_field_size

        version = reader.u16()
        if version != 5:
            raise DWARFError(
                f'unsupported .debug_names version {version} (expected 5)')
        reader.u16()  # padding
        cu_count = reader.u32()
        local_tu_count = reader.u32()
        foreign_tu_count = reader.u32()
        bucket_count = reader.u32()
        name_count = reader.u32()
        abbrev_table_size = reader.u32()
        augmentation_string_size = reader.u32()
        reader.pos += augmentation_string_size
        # The tables that follow are 4-byte aligned (producers emit padding
        # after the augmentation string).
        reader.require((-reader.pos) % 4)
        reader.pos = (reader.pos + 3) & ~3

        # Compilation unit offsets
        cu_offsets = [reader.uint(offset_size) for _ in range(cu_count)]

        # The type unit lists (DWARF v5 6.1.1.1.1): local type unit entries
        # are uword offsets into .debug_info, foreign type unit entries are
        # 8-byte type signatures. Entries that refer to type units are
        # skipped, so the values themselves are not needed here.
        reader.require(
            local_tu_count * offset_size + foreign_tu_count * 8)
        reader.pos += (
            local_tu_count * offset_size + foreign_tu_count * 8)

        # Bucket table: 1-based indexes into the name table, 0 = empty.
        buckets = [reader.u32() for _ in range(bucket_count)]
        for bucket in buckets:
            if bucket > name_count:
                raise DWARFError(
                    '.debug_names bucket points past the end of the name '
                    'table')

        # Hash table (32-bit DJB hashes); present only with buckets.
        if bucket_count > 0:
            reader.require(4 * name_count)
            reader.pos += 4 * name_count

        # Name table: string offsets, then entry-pool offsets.
        name_string_offsets = [
            reader.uint(offset_size) for _ in range(name_count)]
        entry_pool_offsets = [
            reader.uint(offset_size) for _ in range(name_count)]

        # Abbreviation table.
        abbrev_start = reader.pos
        abbrev_end = abbrev_start + abbrev_table_size
        if abbrev_end > unit_end:
            raise DWARFError(
                '.debug_names abbreviation table runs past the end of the '
                'contribution')
        abbreviations = self._parse_abbreviations(reader, abbrev_end)
        reader.pos = abbrev_end

        entry_pool_base = abbrev_end

        structs = DWARFStructs(
            little_endian=self._dwarfinfo.config.little_endian,
            dwarf_format=dwarf_format,
            address_size=self._dwarfinfo.config.default_address_size,
            dwarf_version=5)
        # The substream is truncated at the contribution boundary, so a
        # malformed form value cannot read past the declared length.
        form_stream = io.BytesIO(data[start:unit_end])

        debug_str_sec = self._dwarfinfo.debug_str_sec
        debug_info_sec = self._dwarfinfo.debug_info_sec

        for name_index in range(name_count):
            name = self._read_name(
                debug_str_sec, name_string_offsets[name_index])

            pool_offset = entry_pool_base + entry_pool_offsets[name_index]
            if pool_offset >= unit_end:
                raise DWARFError(
                    '.debug_names entry points past the end of the entry '
                    'pool')

            reader.pos = pool_offset
            name_entries: list[DebugNamesEntry] = []
            while True:
                code = reader.uleb128()
                if code == 0:
                    break
                if code not in abbreviations:
                    raise DWARFError(
                        f'.debug_names entry uses an abbreviation ({code}) '
                        'that is not present in the abbreviation table')

                tag, attr_specs = abbreviations[code]
                cu_index = 0
                is_type_unit = False
                die_offset = None
                for attr_index, attr_form in attr_specs:
                    value = self._read_form_value(
                        form_stream, reader.pos - start, structs, attr_form)
                    # Advance past the bytes the form consumed.
                    reader.pos = start + form_stream.tell()
                    if attr_index == _DW_IDX_compile_unit:
                        cu_index = value
                    elif attr_index == _DW_IDX_type_unit:
                        is_type_unit = True
                    elif attr_index == _DW_IDX_die_offset:
                        die_offset = value

                if not is_type_unit:
                    if die_offset is None:
                        raise DWARFError(
                            '.debug_names entry is missing the '
                            'DW_IDX_die_offset attribute')
                    if cu_index >= cu_count:
                        raise DWARFError(
                            '.debug_names entry references a compilation '
                            'unit that is not listed in the contribution')
                    cu_ofs = cu_offsets[cu_index]
                    abs_die_ofs = cu_ofs + die_offset
                    if (debug_info_sec is not None and
                            not (0 <= cu_ofs < debug_info_sec.size and
                                 0 <= abs_die_ofs < debug_info_sec.size)):
                        raise DWARFError(
                            '.debug_names entry points outside '
                            '.debug_info')
                    name_entries.append(
                        DebugNamesEntry(cu_ofs, abs_die_ofs, tag))

            if name_entries:
                entries.setdefault(name, []).extend(name_entries)
                flat_entries.extend((name, e) for e in name_entries)

        return unit_end

    def _parse_abbreviations(
            self,
            reader: _SectionReader,
            table_end: int
    ) -> dict[int, tuple[str, list[tuple[int, str]]]]:
        """ Parse the abbreviation table up to its terminating zero code.
        """
        abbreviations: dict[int, tuple[str, list[tuple[int, str]]]] = {}
        terminated = table_end == reader.pos
        while reader.pos < table_end:
            code = reader.uleb128()
            if code == 0:
                terminated = True
                break
            tag_value = reader.uleb128()
            tag_name = _TAG_NAME_BY_VALUE.get(tag_value)
            if tag_name is None:
                # Keep it readable; such tags are not expected in practice.
                tag_name = f'DW_TAG_{tag_value:x}'
            attr_specs: list[tuple[int, str]] = []
            while True:
                index_value = reader.uleb128()
                form_value = reader.uleb128()
                if index_value == 0 and form_value == 0:
                    break
                form_name = _FORM_NAME_BY_VALUE.get(form_value)
                if form_name is None:
                    # Remember the unknown form; it raises if an entry
                    # actually uses this abbreviation.
                    form_name = f'__unknown_form_{form_value}'
                attr_specs.append((index_value, form_name))
            if code in abbreviations:
                raise DWARFError(
                    f'duplicate abbreviation code {code} in .debug_names')
            abbreviations[code] = (tag_name, attr_specs)
        # A non-empty table must end with a single zero code; the bounded
        # reader raises if a declaration was not terminated within the
        # declared table size.
        if not terminated:
            raise DWARFError(
                '.debug_names abbreviation table has no terminating entry')
        return abbreviations

    @staticmethod
    def _read_name(
            debug_str_sec: Any,
            string_offset: int) -> str:
        if debug_str_sec is None:
            raise DWARFError(
                '.debug_names references .debug_str, which is not present')
        if not 0 <= string_offset < debug_str_sec.size:
            raise DWARFError(
                '.debug_names name points outside the .debug_str section')
        name_bytes = parse_cstring_from_stream(
            debug_str_sec.stream, string_offset)
        if name_bytes is None:
            raise DWARFError(
                '.debug_names name is not terminated in .debug_str')
        try:
            return name_bytes.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise DWARFError(
                '.debug_names contains a name that is not valid UTF-8') from exc

    @staticmethod
    def _read_form_value(
            form_stream: IO[bytes],
            stream_pos: int,
            structs: DWARFStructs,
            form_name: str) -> Any:
        """ Decode one entry attribute value, with the bounded contribution
            stream.
        """
        form_parser = structs.Dwarf_dw_form.get(form_name)
        if form_parser is None:
            raise DWARFError(
                f'.debug_names entry uses an unsupported/unknown form '
                f'({form_name})')
        try:
            form_stream.seek(stream_pos)
            return form_parser.parse_stream(form_stream)
        except ConstructError as exc:
            raise DWARFError(
                '.debug_names entry data is truncated or invalid') from exc
