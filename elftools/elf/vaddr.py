#-------------------------------------------------------------------------------
# elftools: elf/vaddr.py
#
# Virtual-address oriented, PT_LOAD-backed byte view
#
# This file is in the public domain.
#-------------------------------------------------------------------------------
from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

from ..common.exceptions import ELFAddressConflictError, ELFError

if TYPE_CHECKING:
    from .elffile import ELFFile


__all__ = [
    'VirtualAddressIO',
    'VirtualAddressView',
    'VirtualAddressMap',
    'ELFVirtualAddressView',
    'LoadSegmentAddressView',
]


class _LoadRange:
    """Compact description of one PT_LOAD segment.

    The interval [vaddr, mem_end) is mapped.  [vaddr, file_end_vaddr) is
    file-backed and the remaining bytes up to mem_end are zero-filled.
    """
    __slots__ = (
        'number', 'load_number', 'vaddr', 'file_offset',
        'file_end_offset', 'file_end_vaddr', 'mem_end',
    )

    def __init__(
        self,
        number: int,
        load_number: int,
        vaddr: int,
        file_offset: int,
        filesz: int,
        memsz: int,
    ) -> None:
        self.number = number
        self.load_number = load_number
        self.vaddr = vaddr
        self.file_offset = file_offset
        self.file_end_offset = file_offset + filesz
        self.file_end_vaddr = vaddr + filesz
        self.mem_end = vaddr + memsz

    def contains(self, vaddr: int) -> bool:
        return self.vaddr <= vaddr < self.mem_end

    def is_file_backed(self, vaddr: int) -> bool:
        return vaddr < self.file_end_vaddr


class VirtualAddressView:
    """Read bytes from the ELF's loaded virtual-address layout.

    Unlike direct stream reads at section/segment file offsets, this view joins
    PT_LOAD mappings.  Adjacent mappings are joined even when their payload is
    non-contiguous in the file; p_filesz..p_memsz acts as zero-filled memory.
    Unmapped addresses and inconsistent overlapping mappings are errors.
    """

    def __init__(self, elffile: ELFFile) -> None:
        self._elffile = elffile
        self._stream = elffile.stream
        self.address_bits = elffile.elfclass
        self.address_limit = 1 << elffile.elfclass
        self._segments: list[_LoadRange] = []

        load_number = 0
        for number in range(elffile.num_segments()):
            header = elffile._get_segment_header(number)
            if header['p_type'] != 'PT_LOAD':
                continue

            vaddr = int(header['p_vaddr'])
            offset = int(header['p_offset'])
            filesz = int(header['p_filesz'])
            memsz = int(header['p_memsz'])

            if filesz < 0 or memsz < 0:
                raise ELFError(
                    f'PT_LOAD segment #{number} has a negative size')
            if filesz > memsz:
                raise ELFError(
                    f'PT_LOAD segment #{number} has p_filesz={filesz:#x} '
                    f'larger than p_memsz={memsz:#x}')

            if vaddr < 0 or vaddr >= self.address_limit or \
                    memsz > self.address_limit - vaddr:
                raise ELFError(
                    f'PT_LOAD segment #{number} virtual range '
                    f'[{vaddr:#x}, {vaddr + memsz:#x}) exceeds '
                    f'ELF{self.address_bits} address space')

            file_end = offset + filesz
            stream_len = int(elffile.stream_len)
            if offset < 0 or file_end > stream_len:
                raise ELFError(
                    f'PT_LOAD segment #{number} file payload '
                    f'[{offset:#x}, {file_end:#x}) exceeds input length '
                    f'{stream_len:#x}')

            self._segments.append(
                _LoadRange(
                    number=number,
                    load_number=load_number,
                    vaddr=vaddr,
                    file_offset=offset,
                    filesz=filesz,
                    memsz=memsz,
                )
            )
            load_number += 1

        self._io = VirtualAddressIO(self)

        # Constructing the standard view object also installs it as the
        # ELFFile's active layout; callers that want a detached mapper can
        # keep using the returned object directly.
        elffile.virtual_address_view = self

    @property
    def stream(self) -> VirtualAddressIO:
        """A seekable file-like object whose positions are virtual addresses."""
        return self._io

    def read(self, vaddr: int, size: int) -> bytes:
        """Read exactly *size* bytes from *vaddr*.

        Raises ELFError if the complete interval is not mapped or if
        overlapping PT_LOAD mappings disagree.
        """
        self._check_request(vaddr, size)
        if size == 0:
            return b''

        parts, end_addr = self._gather(vaddr, size, partial=False)
        expected_end = vaddr + size
        if end_addr != expected_end:
            raise ELFError(
                f'Virtual address {end_addr:#x} is not covered by a '
                'contiguous PT_LOAD mapping')
        return b''.join(parts)

    def read_prefix(self, vaddr: int, max_size: int) -> tuple[bytes, int]:
        """Read up to *max_size* contiguous mapped bytes.

        Returns the bytes and the address immediately after them.  A gap or
        the ELF address-space boundary ends the prefix instead of being
        zero-filled or wrapped.  This is intended for file-like read()
        semantics and C-string scanning.
        """
        if not isinstance(vaddr, int) or not isinstance(max_size, int):
            raise TypeError('virtual address and size must be integers')
        if max_size < 0:
            raise ELFError(f'Negative read size: {max_size}')
        if vaddr < 0 or vaddr >= self.address_limit:
            raise ELFError(
                f'Virtual address {vaddr:#x} is outside ELF'
                f'{self.address_bits} address space')

        # File-like reads may stop at the address-space boundary.  The strict
        # read() API still rejects a requested interval past the bit width.
        size = min(max_size, self.address_limit - vaddr)
        if size == 0:
            return b'', vaddr
        parts, end_addr = self._gather(vaddr, size, partial=True)
        return b''.join(parts), end_addr

    def vaddr_for_file_offset(self, offset: int) -> int:
        """Translate a PT_LOAD file offset to its virtual address.

        If *offset* is not a PT_LOAD payload offset but is itself a mapped
        virtual address, accept it as a virtual address.  This keeps older
        callers that pass ``get_table_offset()`` file offsets working while
        also allowing dynamic tag pointers.
        """
        matches: list[int] = []
        for seg in self._segments:
            if seg.file_offset <= offset < seg.file_end_offset:
                matches.append(seg.vaddr + offset - seg.file_offset)

        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            # Preserve the historical first-segment behavior of
            # ELFFile.address_offsets().  Internal callers that know the
            # d_ptr should pass it explicitly to avoid this ambiguity.
            return matches[0]

        if self.is_mapped(offset):
            return offset

        raise ELFError(
            f'File offset {offset:#x} is not in a PT_LOAD payload and '
            f'{offset:#x} is not a mapped virtual address')

    def is_mapped(self, vaddr: int) -> bool:
        return any(seg.contains(vaddr) for seg in self._segments)

    def read_cstring(self, vaddr: int, chunk_size: int = 64) -> bytes:
        """Read a NUL-terminated string through the virtual layout.

        Chunk reads use :meth:`read_prefix`, so a NUL in the mapped prefix is
        valid even if the following unused part of a 64-byte chunk would reach
        an unmapped gap.  A gap before the terminating NUL is an error.
        """
        if chunk_size <= 0:
            raise ValueError('chunk_size must be positive')

        chunks: list[bytes] = []
        pos = vaddr
        while True:
            chunk, end = self.read_prefix(pos, chunk_size)
            nul = chunk.find(b'\x00')
            if nul != -1:
                chunks.append(chunk[:nul])
                return b''.join(chunks)

            chunks.append(chunk)
            if len(chunk) < chunk_size:
                raise ELFError(
                    f'Unterminated C string at virtual address {vaddr:#x}: '
                    f'unmapped address {end:#x}')
            pos = end

    def _check_request(self, vaddr: int, size: int) -> None:
        if not isinstance(vaddr, int) or not isinstance(size, int):
            raise TypeError('virtual address and size must be integers')
        if size < 0:
            raise ELFError(f'Negative read size: {size}')
        if vaddr < 0 or vaddr >= self.address_limit:
            raise ELFError(
                f'Virtual address {vaddr:#x} is outside ELF'
                f'{self.address_bits} address space')
        if size > self.address_limit - vaddr:
            raise ELFError(
                f'Virtual address range [{vaddr:#x}, {vaddr + size:#x}) '
                f'exceeds ELF{self.address_bits} address space')

    def _gather(
        self,
        vaddr: int,
        size: int,
        *,
        partial: bool,
    ) -> tuple[list[bytes], int]:
        end = vaddr + size
        pos = vaddr
        parts: list[bytes] = []

        while pos < end:
            covering: list[_LoadRange] = []
            chunk_end = end

            # One O(number-of-PT_LOADs) sweep both finds mappings covering
            # pos and the next segment start/source boundary.  Splitting at
            # future segment starts is necessary to validate overlaps that
            # begin in the middle of an otherwise homogeneous chunk.
            for seg in self._segments:
                if pos < seg.vaddr < chunk_end:
                    chunk_end = seg.vaddr
                if seg.contains(pos):
                    covering.append(seg)
                    source_end = (
                        seg.file_end_vaddr
                        if seg.is_file_backed(pos)
                        else seg.mem_end
                    )
                    if source_end < chunk_end:
                        chunk_end = source_end

            if not covering:
                if partial:
                    break
                raise ELFError(
                    f'Virtual address {pos:#x} is not covered by any '
                    'PT_LOAD segment')

            if chunk_end <= pos:
                # Defensive: boundaries above should guarantee progress.
                raise ELFError(
                    f'Cannot advance virtual address read at {pos:#x}')

            length = chunk_end - pos
            reference = covering[0]
            reference_data, reference_is_zero = self._read_source(
                reference, pos, length)

            for other in covering[1:]:
                other_data, other_is_zero = self._read_source(
                    other, pos, length)
                conflict_at = self._first_conflict(
                    pos,
                    reference_data,
                    reference_is_zero,
                    other_data,
                    other_is_zero,
                )
                if conflict_at is not None:
                    raise ELFAddressConflictError(
                        self._conflict_message(
                            conflict_at, reference, other),
                        address=conflict_at,
                        segment_indices=(
                            reference.number, other.number),
                    )

            parts.append(
                b'\x00' * length
                if reference_is_zero
                else reference_data
            )
            pos = chunk_end

        return parts, pos

    def _read_source(
        self,
        seg: _LoadRange,
        pos: int,
        length: int,
    ) -> tuple[bytes, bool]:
        if not seg.is_file_backed(pos):
            return b'', True

        file_offset = seg.file_offset + (pos - seg.vaddr)
        self._stream.seek(file_offset, io.SEEK_SET)
        data = self._stream.read(length)
        if data is None or len(data) != length:
            found = 0 if data is None else len(data)
            raise ELFError(
                f'Short read from PT_LOAD segment #{seg.number} at file '
                f'offset {file_offset:#x}: wanted {length} bytes, got {found}')
        return data, False

    @staticmethod
    def _first_conflict(
        pos: int,
        left_data: bytes,
        left_zero: bool,
        right_data: bytes,
        right_zero: bool,
    ) -> int | None:
        if left_zero and right_zero:
            return None

        if left_zero:
            index = next((i for i, value in enumerate(right_data) if value), None)
            return None if index is None else pos + index

        if right_zero:
            index = next((i for i, value in enumerate(left_data) if value), None)
            return None if index is None else pos + index

        if left_data == right_data:
            return None
        return pos + next(
            i for i, (a, b) in enumerate(zip(left_data, right_data))
            if a != b
        )

    @staticmethod
    def _conflict_message(
        address: int,
        first: _LoadRange,
        second: _LoadRange,
    ) -> str:
        return (
            f'PT_LOAD mapping conflict at virtual address '
            f'{address:#x}: program segment #{first.number} '
            f'(PT_LOAD #{first.load_number}) disagrees with program segment '
            f'#{second.number} (PT_LOAD #{second.load_number})'
        )


class VirtualAddressIO(io.BufferedIOBase):
    """A seekable binary stream where seek positions are virtual addresses.

    Fixed-size read(n) calls are exact and raise ELFError for an unmapped
    hole.  Negative/read-all calls return a contiguous mapped prefix.
    """

    def __init__(self, view: VirtualAddressView) -> None:
        super().__init__()
        self._view = view
        self._pos = 0

    @property
    def view(self) -> VirtualAddressView:
        return self._view

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self._view.address_limit + offset
        else:
            raise ValueError(f'Invalid whence: {whence}')
        self._pos = pos
        return pos

    def read(self, size: int | None = -1) -> bytes:
        if self.closed:
            raise ValueError('read from closed virtual address stream')
        if size is None or size < 0:
            # read-all semantics: return the contiguous mapped prefix.
            data, end = self._view.read_prefix(
                self._pos, self._view.address_limit - self._pos)
        else:
            # Exact reads make unmapped holes surface as ELFError instead of
            # being misreported as Construct short reads.
            data = self._view.read(self._pos, size)
            end = self._pos + size
        self._pos = end
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        count = len(data)
        buffer[:count] = data
        return count


# Descriptive aliases for the independently chosen mapping representation.
VirtualAddressMap = VirtualAddressView
ELFVirtualAddressView = VirtualAddressView
LoadSegmentAddressView = VirtualAddressView
