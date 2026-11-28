#-------------------------------------------------------------------------------
# elftools: elf/trusted_session.py
#
# Trusted DWARF sessions: follow .gnu_debuglink and .gnu_debugaltlink/.debug_sup
# chains by object identity, with every consumed byte digest-verified.
#
# This code is in the public domain
#-------------------------------------------------------------------------------
"""Trusted DWARF sessions for untrusted binaries.

When the binary under analysis may be hostile, a debug link name is itself
untrusted data. Opening a local file because a section mentions its name lets
the input choose what gets parsed. A :class:`TrustedDWARFSession` removes
name-based lookup from the loop:

* The caller supplies a *manifest* mapping object id -> SHA-256, a *target
  map* keyed by ``(referrer_id, link_name)`` -> target id, and a *fetch*
  callback that returns a stream for an object id.
* Links are resolved only through the target map. A link with no map entry is
  a hard failure; the session never falls back to opening a file by name.
* Every object's consumed bytes are verified against the manifest. A mismatch
  raises :class:`~elftools.common.exceptions.TrustedDWARFError` (an
  ``ELFError``) naming the object and the reference edge, before any DWARF
  data from that object is handed out.
* Multi-hop chains work. Two referrers may use the same link name to reach
  different targets (the map is keyed by referrer too); a diamond converges on
  one verified object; a cycle is reported with the full reference chain
  instead of exhausting the stack.
* Verified bytes are captured per object, and every later read of that object
  comes from the captured bytes. Closing or rewriting the caller's original
  stream cannot change what the session serves; a fresh session re-fetches and
  re-verifies, so replaced content is discovered rather than reused.

When dependencies are read
--------------------------
The session verifies the *link closure* it is asked for, then parses DIEs
lazily:

* ``open_root`` reads the main object, hashes it, and keeps its bytes.
* The first ``get_dwarf_info`` walks the links that object declares: each
  mapped edge is fetched, hashed, captured and checked against the link's own
  claim (the CRC32 in ``.gnu_debuglink``), and its declared links are walked
  in turn. The root's closure is thus pinned before any of its DWARF data is
  returned, which is what makes "refuse on a missing or mismatched edge"
  unconditional rather than dependent on which attribute a query happens to
  touch, and what lets a cycle be diagnosed up front with its whole chain.
* CU and DIE parsing stays lazy, per query, on top of the captured bytes.

The alternative, deferring each object until a specific reference needs it,
lowers peak memory (only touched objects are held) and shortens the common
case where a query never reaches a supplementary object; but the first
reference into each object then pauses to fetch and hash, a broken edge deep
in the graph is discovered late, and a cycle can only be reported once a query
walks far enough to close it. Pinning the closure trades those for a larger
peak (the closure's bytes plus each ELFFile view) and a longer first result,
in exchange for an auditable, complete graph and predictable failures.
Either way the retained bytes are session-scoped: there is no module-level
cache, and ``close()`` drops everything so the next session must fetch again.
"""
from __future__ import annotations

import hashlib
import io
import os
from collections.abc import Collection, Mapping
from typing import IO, Any, Callable, NamedTuple

from ..common.exceptions import ELFError, TrustedDWARFError
from ..common.utils import struct_parse
from ..dwarf.dwarf_util import _file_crc32
from ..dwarf.dwarfinfo import DWARFInfo
from .elffile import ELFFile

# A stream fetcher takes an object id and returns a readable binary stream.
# The session reads it to the end once, then closes it.
StreamFetcher = Callable[[str], IO[bytes]]


class LinkKind:
    """The link sections a trusted session understands."""

    DEBUGLINK = '.gnu_debuglink'
    ALT = '.gnu_debugaltlink'
    SUP = '.debug_sup'


class TrustedObject(NamedTuple):
    """One verified object in a session."""

    object_id: str
    sha256: str
    # The object's bytes, captured at verification time. Every DWARF read for
    # this object is served from these bytes, never from the caller's stream.
    data: bytes
    elffile: ELFFile


class ReferenceEdge(NamedTuple):
    """A link that was followed and verified."""

    referrer_id: str
    link_name: str
    section: str
    target_id: str


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_manifest(manifest: Mapping[str, str]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for object_id, digest in manifest.items():
        if not isinstance(object_id, str) or not object_id:
            raise ValueError('manifest object ids must be non-empty strings')
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(
                f'manifest entry {object_id!r} is not a SHA-256 hex digest')
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ValueError(
                f'manifest entry {object_id!r} is not a SHA-256 hex digest') from exc
        normalized[object_id] = digest.lower()
    return normalized


def parse_gnu_debuglink(elf: ELFFile, section: Any) -> tuple[str, int]:
    """Return (file name, CRC32) declared by a .gnu_debuglink section."""
    parsed = struct_parse(
        elf.structs.Gnu_debuglink, section.stream, section.header.sh_offset)
    return os.fsdecode(parsed.filename), parsed.checksum


def parse_gnu_debugaltlink(elf: ELFFile, section: Any) -> tuple[str, bytes]:
    """Return (file name, build id) declared by a .gnu_debugaltlink section.

    ``section`` is either an ELF section or a DebugSectionDescriptor. Both
    expose the bytes as ``.stream`` starting at offset 0.
    """
    offset = 0 if hasattr(section, 'global_offset') else section.header.sh_offset
    parsed = struct_parse(
        elf.structs.Elf_debugaltlink, section.stream, offset)
    return os.fsdecode(parsed.sup_filename), bytes(parsed.sup_checksum)


def parse_debug_sup(
    section: Any, little_endian: bool = True,
) -> tuple[int, str] | None:
    """Return (is_supplementary, file name) for a .debug_sup section.

    DWARFStructs already models the layout; reuse it instead of a second
    parser. ``section`` is either an ELF section (whose stream is the whole
    file) or a DebugSectionDescriptor (whose stream is just the section).
    """
    from ..dwarf.structs import DWARFStructs
    offset = 0 if hasattr(section, 'global_offset') else section.header.sh_offset
    structs = DWARFStructs(
        little_endian=little_endian, dwarf_format=32, address_size=8)
    parsed = struct_parse(structs.Dwarf_debugsup, section.stream, offset)
    name = parsed.sup_filename
    return parsed.is_supplementary, (
        os.fsdecode(name) if isinstance(name, bytes) else name)


class TrustedDWARFSession:
    """A verified view of the main object and the debug objects it reaches.

    Construct one per analysis run::

        session = TrustedDWARFSession(
            manifest={'app': '<sha256>', 'app.dbg': '<sha256>',
                      'types.dbg': '<sha256>'},
            targets={('app', 'app.dbg'): 'app.dbg',
                     ('app.dbg', 'types.dbg'): 'types.dbg'},
            fetch=load_by_id,
        )
        with session:
            elf = session.open_root(root_stream)
            dwarfinfo = elf.get_dwarf_info(trusted_session=session)
            # or, equivalently, session.get_dwarf_info()

    ``close()`` (or leaving the ``with`` block) releases the verified byte
    copies; the session is not reusable afterwards.
    """

    def __init__(
        self,
        manifest: Mapping[str, str],
        targets: Mapping[tuple[str, str], str] | Mapping[str, Mapping[str, str]],
        fetch: StreamFetcher,
    ) -> None:
        self._manifest = _normalize_manifest(manifest)
        self._targets = self._normalize_targets(targets)
        self._fetch = fetch

        # Verified objects keyed by id. Session-scoped on purpose: there is
        # no module-level cache of untrusted content.
        self._objects: dict[str, TrustedObject] = {}
        # DWARFInfo per object id, built lazily from the verified bytes.
        self._dwarfinfos: dict[str, DWARFInfo] = {}
        # The reference path (object ids) whose links are being expanded,
        # outermost first. A repeated id is a cycle.
        self._load_stack: list[str] = []
        # The concrete edges from the current root to the expansion point,
        # as (referrer_id, link_name, section, target_id). Populated just
        # before the target is fetched and popped once it is expanded.
        self._edge_stack: list[tuple[str, str, str, str]] = []
        # Every edge that was followed and verified, in order.
        self.edges: list[ReferenceEdge] = []
        # Root objects opened with open_root(), keyed by id.
        self._roots: dict[str, ELFFile] = {}
        # The root currently being expanded (for error chains), and the
        # most recently opened root (default for get_dwarf_info()).
        self._current_root_id: str | None = None
        self._last_root_id: str | None = None
        self._closed = False

    #------------------------------------------------------------------- setup

    @staticmethod
    def _normalize_targets(
        targets: Mapping[tuple[str, str], str] | Mapping[str, Mapping[str, str]],
    ) -> dict[tuple[str, str], str]:
        result: dict[tuple[str, str], str] = {}
        for key, value in targets.items():
            if isinstance(key, tuple):
                if len(key) != 2:
                    raise ValueError('target map keys must be (referrer, name)')
                referrer, name = key
                if not isinstance(referrer, str) or not isinstance(name, str):
                    raise ValueError('target map keys must be string pairs')
                if not isinstance(value, str):
                    raise ValueError('target map values must be object ids')
                result[(referrer, name)] = value
            else:
                # Also accept {'referrer': {'name': target}}.
                if not isinstance(key, str) or not isinstance(value, Mapping):
                    raise ValueError(
                        'target map must be {(referrer, name): target} or '
                        '{referrer: {name: target}}')
                for name, target in value.items():
                    if not isinstance(name, str) or not isinstance(target, str):
                        raise ValueError(
                            'target map must map string names to object ids')
                    result[(key, name)] = target
        return result

    def _require_open(self) -> None:
        if self._closed:
            raise ELFError('TrustedDWARFSession is closed')

    #--------------------------------------------------------------- loading

    def open_root(
        self,
        stream: IO[bytes],
        object_id: str | None = None,
    ) -> ELFFile:
        """Read, hash and verify one main object; return its ELFFile.

        If ``object_id`` is omitted it is inferred from the manifest by digest;
        that fails loudly if the bytes match no entry or several. ``open_root``
        may be called more than once, which lets a single session hold several
        top-level binaries sharing a verified target.
        """
        self._require_open()
        data = stream.read()
        actual = _sha256_hex(data)

        if object_id is None:
            candidates = sorted(
                oid for oid, digest in self._manifest.items() if digest == actual)
            if not candidates:
                raise TrustedDWARFError(
                    'root stream digest does not match any manifest entry: '
                    f'got {actual}', object_id=None, chain=('<root>',))
            if len(candidates) > 1:
                raise TrustedDWARFError(
                    'root stream digest matches several manifest ids '
                    f'({", ".join(candidates)}); pass object_id explicitly',
                    object_id=None, chain=('<root>',))
            object_id = candidates[0]

        expected = self._manifest.get(object_id)
        if expected is None:
            raise TrustedDWARFError(
                f'object {object_id!r} is not in the manifest',
                object_id=object_id, chain=(object_id,))
        if actual != expected:
            raise TrustedDWARFError(
                f'SHA-256 mismatch for object {object_id!r}: expected '
                f'{expected}, got {actual}', object_id=object_id,
                chain=(object_id,))

        obj = self._objects.get(object_id)
        if obj is None:
            obj = self._capture(object_id, actual, data)
        self._roots[object_id] = obj.elffile
        self._last_root_id = object_id
        return obj.elffile

    def _capture(
        self, object_id: str, digest: str, data: bytes,
    ) -> TrustedObject:
        """Build a private ELFFile over a verified copy of the bytes."""
        try:
            elffile = ELFFile(io.BytesIO(data), object_id=object_id)
        except ELFError as exc:
            raise TrustedDWARFError(
                f'object {object_id!r} is not a usable ELF container: {exc}',
                object_id=object_id,
                chain=self._chain_tuple()) from exc
        obj = TrustedObject(object_id, digest, data, elffile)
        self._objects[object_id] = obj
        return obj

    def _fetch_verify(self, object_id: str) -> TrustedObject:
        """Fetch an object by id, verify its digest, capture its bytes."""
        cached = self._objects.get(object_id)
        if cached is not None:
            return cached

        # The chain already ends with this object: _follow_edge pushes the
        # hop before fetching the target.
        chain = self._chain_tuple()
        expected = self._manifest.get(object_id)
        if expected is None:
            raise TrustedDWARFError(
                f'object {object_id!r} is not in the manifest; reference '
                'chain: ' + self._format_chain(chain),
                object_id=object_id, chain=chain)

        try:
            stream = self._fetch(object_id)
        except ELFError:
            raise
        except Exception as exc:  # noqa: BLE001 - fetcher is caller code
            raise TrustedDWARFError(
                f'failed to fetch object {object_id!r}: {exc}; reference '
                'chain: ' + self._format_chain(chain),
                object_id=object_id, chain=chain) from exc

        try:
            data = stream.read()
        finally:
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - close is best effort
                pass

        actual = _sha256_hex(data)
        if actual != expected:
            raise TrustedDWARFError(
                f'SHA-256 mismatch for object {object_id!r}: expected '
                f'{expected}, got {actual}; reference chain: '
                + self._format_chain(chain),
                object_id=object_id, chain=chain)
        return self._capture(object_id, actual, data)

    def object_for_id(self, object_id: str) -> ELFFile:
        """Fetch, verify and return the ELFFile for any object id."""
        self._require_open()
        return self._fetch_verify(object_id).elffile

    #------------------------------------------------------------- inspection

    def verified_ids(self) -> Collection[str]:
        """Ids of objects fetched and verified so far, in fetch order."""
        return tuple(self._objects)

    def verified_object(self, object_id: str) -> TrustedObject:
        """Return the verified record for an already-loaded object."""
        obj = self._objects.get(object_id)
        if obj is None:
            raise KeyError(object_id)
        return obj

    def is_root(self, object_id: str) -> bool:
        return object_id in self._roots

    def object_id_of(self, elffile: ELFFile) -> str:
        """Return the id of an ELFFile created by this session."""
        object_id = elffile.object_id
        if object_id is None:
            raise ELFError('ELFFile is not bound to a trusted session')
        obj = self._objects.get(object_id)
        if obj is None or obj.elffile is not elffile:
            raise ELFError('ELFFile is not bound to a trusted session')
        return object_id

    def declared_links(self, object_id: str) -> list[tuple[str, str]]:
        """Return [(section, link_name)] the object declares, without
        following or verifying any of them.

        Lets a caller audit the declared edges against the target map before
        asking for any DWARF data.
        """
        obj = self._objects.get(object_id)
        if obj is None:
            raise KeyError(object_id)
        elf = obj.elffile
        links: list[tuple[str, str]] = []
        debuglink = elf.get_section_by_name(LinkKind.DEBUGLINK)
        if debuglink is not None:
            name, _crc = parse_gnu_debuglink(elf, debuglink)
            links.append((LinkKind.DEBUGLINK, name))
        sup_sec = elf.get_section_by_name(LinkKind.SUP)
        if sup_sec is not None:
            sup = parse_debug_sup(sup_sec, elf.little_endian)
            if sup is not None and sup[0] == 0:
                links.append((LinkKind.SUP, sup[1]))
        alt_sec = elf.get_section_by_name(LinkKind.ALT)
        if alt_sec is not None:
            name, _build_id = parse_gnu_debugaltlink(elf, alt_sec)
            links.append((LinkKind.ALT, name))
        return links

    #------------------------------------------------------------- resolution

    @staticmethod
    def _format_chain(chain: tuple[str, ...]) -> str:
        """Render a chain of ids/hop labels on one line."""
        return ' '.join(chain)

    def _chain_tuple(
        self, pending: tuple[str, str, str, str] | None = None,
    ) -> tuple[str, ...]:
        """The reference path from the current root to the expansion point.

        Alternates object ids and hop labels, e.g.
        ``('app', "-[.gnu_debuglink 'dbg']->", 'dbg')``. ``pending`` adds one
        more hop that is being considered but not yet pushed (used for error
        reporting). ``edges`` exposes followed hops structurally.
        """
        root = self._current_root_id or '<root>'
        chain: list[str] = [root]
        hops = list(self._edge_stack)
        if pending is not None:
            hops.append(pending)
        for _referrer, name, section, target in hops:
            chain.append(f'-[{section} {name!r}]->')
            chain.append(target)
        return tuple(chain)

    def _lookup_target(
        self, referrer_id: str, link_name: str, section: str,
    ) -> str:
        target_id = self._targets.get((referrer_id, link_name))
        if target_id is None:
            chain = self._chain_tuple(
                (referrer_id, link_name, section, '<unmapped>'))
            raise TrustedDWARFError(
                f'no target mapped for link {link_name!r} in {section} from '
                f'object {referrer_id!r}; refusing to open a file by name. '
                'Reference chain: ' + self._format_chain(chain),
                object_id=None, chain=chain)
        if target_id not in self._manifest:
            chain = self._chain_tuple(
                (referrer_id, link_name, section, target_id))
            raise TrustedDWARFError(
                f'link {link_name!r} from {referrer_id!r} maps to object '
                f'{target_id!r}, which is not in the manifest. Reference '
                'chain: ' + self._format_chain(chain),
                object_id=target_id, chain=chain)
        return target_id

    def _verify_link_declaration(
        self, referrer_id: str, target: TrustedObject, section: str,
    ) -> None:
        """Enforce the link's own integrity claim, apart from the manifest.

        The manifest proves *which* bytes were consumed; the CRC32 stored in
        .gnu_debuglink is the link's own statement about the named file. Both
        must agree, so a manifest that matches a forged file cannot mask a
        link whose declaration is false.
        """
        if section != LinkKind.DEBUGLINK:
            return
        referrer = self._objects.get(referrer_id)
        if referrer is None:
            return
        link_sec = referrer.elffile.get_section_by_name(LinkKind.DEBUGLINK)
        if link_sec is None:
            return
        _name, declared_crc = parse_gnu_debuglink(referrer.elffile, link_sec)
        actual_crc = _file_crc32(io.BytesIO(target.data))
        if actual_crc != declared_crc:
            chain = self._chain_tuple()
            raise TrustedDWARFError(
                f'CRC32 mismatch for object {target.object_id!r}: '
                f'.gnu_debuglink in {referrer_id!r} declares '
                f'0x{declared_crc:08x} but the verified bytes have '
                f'0x{actual_crc:08x}. Reference chain: ' + self._format_chain(chain),
                object_id=target.object_id, chain=chain)

    def _follow_edge(
        self, referrer_id: str, link_name: str, section: str,
    ) -> DWARFInfo:
        """Map, fetch, verify and expand one link; return the target's info.

        The edge is recorded once the target's bytes are verified, before its
        own links are expanded, so ``edges`` is in discovery order and only
        ever contains edges whose digest and declaration both held.
        """
        target_id = self._lookup_target(referrer_id, link_name, section)
        self._edge_stack.append(
            (referrer_id, link_name, section, target_id))
        try:
            target = self._fetch_verify(target_id)
            self._verify_link_declaration(referrer_id, target, section)
            edge = ReferenceEdge(referrer_id, link_name, section, target_id)
            if edge not in self.edges:
                self.edges.append(edge)
            target_info = self._ensure_info(target_id)
        finally:
            self._edge_stack.pop()
        return target_info

    def _cycle_error(self, object_id: str) -> TrustedDWARFError:
        start = self._load_stack.index(object_id)
        loop = self._load_stack[start:] + [object_id]
        chain = self._chain_tuple()
        return TrustedDWARFError(
            'cyclic DWARF link chain refused: ' + ' -> '.join(loop)
            + '; reference path: ' + self._format_chain(chain),
            object_id=object_id, chain=chain)

    #------------------------------------------------------------ DWARF build

    def dwarf_info_for(
        self,
        elffile: ELFFile,
        *,
        follow_links: bool = True,
        relocate_dwarf_sections: bool = True,
    ) -> DWARFInfo:
        """Entry point used by ELFFile.get_dwarf_info(trusted_session=...)."""
        self._require_open()
        object_id = self.object_id_of(elffile)
        return self._ensure_info(
            object_id, follow_links=follow_links,
            relocate_dwarf_sections=relocate_dwarf_sections)

    def get_dwarf_info(
        self,
        object_id: str | None = None,
        *,
        follow_links: bool = True,
        relocate_dwarf_sections: bool = True,
    ) -> DWARFInfo:
        """Return a verified object's DWARFInfo.

        With no ``object_id`` the most recently opened root is used.
        """
        self._require_open()
        if object_id is None:
            object_id = self._last_root_id
            if object_id is None:
                raise ELFError('open_root() has not been called')
        elffile = self._roots.get(object_id)
        if elffile is None:
            elffile = self.object_for_id(object_id)
        return self.dwarf_info_for(
            elffile, follow_links=follow_links,
            relocate_dwarf_sections=relocate_dwarf_sections)

    def _ensure_info(
        self,
        object_id: str,
        *,
        follow_links: bool = True,
        relocate_dwarf_sections: bool = True,
    ) -> DWARFInfo:
        # Only the link-following view is cached: it is the fully verified
        # closure that a session guarantees. A follow_links=False request gets
        # an unlinked view of this object alone and must not be reused for a
        # later linked query (or vice versa).
        if follow_links:
            info = self._dwarfinfos.get(object_id)
            if info is not None:
                return info
        if object_id in self._load_stack:
            raise self._cycle_error(object_id)

        previous_root = self._current_root_id
        if not self._load_stack:
            self._current_root_id = object_id
        obj = self._fetch_verify(object_id)
        self._load_stack.append(object_id)
        try:
            info = obj.elffile.get_dwarf_info(
                relocate_dwarf_sections=relocate_dwarf_sections,
                follow_links=False)

            if not follow_links:
                return info

            if not info.has_debug_info:
                redirect = self._debuglink_redirect(object_id, obj)
                if redirect is not None:
                    self._dwarfinfos[object_id] = redirect
                    return redirect

            self._attach_supplementary(info, object_id)
            self._dwarfinfos[object_id] = info
            return info
        finally:
            self._load_stack.pop()
            if not self._load_stack:
                self._current_root_id = previous_root

    def _debuglink_redirect(
        self, object_id: str, obj: TrustedObject,
    ) -> DWARFInfo | None:
        link_sec = obj.elffile.get_section_by_name(LinkKind.DEBUGLINK)
        if link_sec is None:
            return None
        name, _crc = parse_gnu_debuglink(obj.elffile, link_sec)
        return self._follow_edge(object_id, name, LinkKind.DEBUGLINK)

    def _attach_supplementary(self, info: DWARFInfo, object_id: str) -> None:
        section: str | None = None
        link_name: str | None = None
        if info.debug_sup_sec is not None:
            parsed = parse_debug_sup(
                info.debug_sup_sec,
                self._objects[object_id].elffile.little_endian)
            if parsed is not None and parsed[0] == 0:
                section, link_name = LinkKind.SUP, parsed[1]
        if section is None and info.gnu_debugaltlink_sec is not None:
            alt = parse_gnu_debugaltlink(
                self._objects[object_id].elffile, info.gnu_debugaltlink_sec)
            section, link_name = LinkKind.ALT, alt[0]
        if section is None or link_name is None:
            return

        # Verified eagerly: the target's DWARFInfo (and any links it declares)
        # is built now, so a missing/mismatched edge or a cycle is rejected
        # before the referrer's DWARF data is returned. The supplementary
        # object's own id stays on its DWARFInfo, so names read from it are
        # attributed to it rather than to the referrer.
        info.supplementary_dwarfinfo = self._follow_edge(
            object_id, link_name, section)

    #----------------------------------------------------------------- cleanup

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for info in self._dwarfinfos.values():
            info.supplementary_dwarfinfo = None
        for obj in self._objects.values():
            try:
                obj.elffile.close()
            except Exception:  # noqa: BLE001 - close is best effort
                pass
        self._dwarfinfos.clear()
        self._objects.clear()
        self._load_stack.clear()
        self._edge_stack.clear()
        self._roots.clear()
        self._current_root_id = None
        self._last_root_id = None

    def __enter__(self) -> TrustedDWARFSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
