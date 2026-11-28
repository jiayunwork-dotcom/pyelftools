#!/usr/bin/env python3
"""Terminal demonstration of trusted DWARF sessions.

The fixtures live with the regression tests; the demo reuses them so it
exercises exactly the same graph shapes. Run from anywhere with isolated
Python and pass the fixture directory as an argument:

    python3 -I scripts/demo_trusted_dwarf_session.py \
        test/testfiles_for_unittests

Everything the demo reads is treated as untrusted bytes. The "fallback" case
below deliberately shows that a link with no target-map entry is refused
rather than opened by name, even when a file with that name exists on disk.
"""
from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from elftools.common.exceptions import TrustedDWARFError  # noqa: E402
from elftools.elf.trusted_session import (  # noqa: E402
    TrustedDWARFSession,
)
from test import trusted_dwarf_fixtures as fx  # noqa: E402


def heading(title: str) -> None:
    print('\n=== ' + title + ' ===')


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Shelf:
    """A named object store; a fetcher plus a manifest over the same bytes."""

    def __init__(self, blobs: dict[str, bytes]):
        self.blobs = blobs
        self.fetch_calls: list[str] = []

    def manifest(self) -> dict[str, str]:
        return {name: sha(blob) for name, blob in self.blobs.items()}

    def fetch(self, object_id: str) -> io.BytesIO:
        self.fetch_calls.append(object_id)
        return io.BytesIO(self.blobs[object_id])


def show_error(label: str, callback) -> TrustedDWARFError:
    try:
        callback()
    except TrustedDWARFError as exc:
        print(f'{label}: REFUSED')
        print(f'    object: {exc.object_id}')
        print(f'    chain : {" ".join(exc.chain or ())}')
        print(f'    what  : {exc}')
        return exc
    raise SystemExit(f'{label}: expected TrustedDWARFError')


def names_from(info) -> list[bytes]:
    return sorted(
        attr.value for cu in info.iter_CUs() for die in cu.iter_DIEs()
        if (attr := die.attributes.get('DW_AT_name')) is not None
        and isinstance(attr.value, bytes))


#-------------------------------------------------------------------------------
# Real-world fixtures
#-------------------------------------------------------------------------------

def debuglink_demo(fixture_dir: Path) -> None:
    heading('debuglink: follow .gnu_debuglink by id, verify the digest')
    shelf = Shelf({
        'app': (fixture_dir / 'debuglink').read_bytes(),
        'debuglink.debug': (fixture_dir / 'debuglink.debug').read_bytes(),
    })
    session = TrustedDWARFSession(
        shelf.manifest(), {('app', 'debuglink.debug'): 'debuglink.debug'},
        shelf.fetch)
    with session:
        elf = session.open_root(io.BytesIO(shelf.blobs['app']))
        info = elf.get_dwarf_info(trusted_session=session)
        print('verified ids :', session.verified_ids())
        for edge in session.edges:
            print(f'edge         : {edge.referrer_id} -[{edge.section} '
                  f'{edge.link_name!r}]-> {edge.target_id}')
        subprograms = sorted(
            attr.value for cu in info.iter_CUs() for die in cu.iter_DIEs()
            if die.tag == 'DW_TAG_subprogram'
            and (attr := die.attributes.get('DW_AT_name')) is not None)
        print('subprograms  :', subprograms)
        sample = next(
            die for cu in info.iter_CUs() for die in cu.iter_DIEs()
            if die.tag == 'DW_TAG_subprogram')
        print('every DIE id :', sample.object_id,
              '(DWARF lives in the linked object)')


def altlink_demo(fixture_dir: Path) -> None:
    heading('altlink: supplementary strings and types carry their source')
    primary = (fixture_dir / 'test_gnudebugaltlink1.debug').read_bytes()
    common = (fixture_dir / 'test_gnudebugaltlink.common').read_bytes()
    shelf = Shelf({'app': primary, 'common': common})
    session = TrustedDWARFSession(
        shelf.manifest(), {('app', 'test_gnudebugaltlink.common'): 'common'},
        shelf.fetch)
    with session:
        info = session.get_dwarf_info('app')
        print('verified ids :', session.verified_ids())
        shown = 0
        for cu in info.iter_CUs():
            for die in cu.iter_DIEs():
                attr = die.attributes.get('DW_AT_name')
                if attr is None or attr.form != 'DW_FORM_GNU_strp_alt':
                    continue
                print(f'{die.tag:>20} @0x{die.offset:<4x} in {die.object_id}'
                      f'  name={attr.value!r}'
                      f'  source={attr.source_object_id}'
                      f'@{attr.source_offset:#x}')
                shown += 1
                if shown == 4:
                    break
            if shown == 4:
                break
        for cu in info.iter_CUs():
            for die in cu.iter_DIEs():
                attr = die.attributes.get('DW_AT_type')
                if attr is None or attr.form != 'DW_FORM_GNU_ref_alt':
                    continue
                target = die.get_DIE_from_attribute('DW_AT_type')
                print(f'type edge    : {die.tag} in {die.object_id} -> '
                      f'{target.tag} in {target.object_id} '
                      f'@0x{target.offset:x}')
                print(f'provenance   : {die.reference_target("DW_AT_type")}')
                break
            else:
                continue
            break


#-------------------------------------------------------------------------------
# Synthetic graph shapes
#-------------------------------------------------------------------------------

def _object(label: str, *, sections=None) -> bytes:
    spec = fx.DwarfSpec(
        [fx.CuSpec(fx.DieSpec('DW_TAG_compile_unit',
                              [(0x03, fx.FORM_STRP, 1)]))],
        b'\x00' + label.encode() + b'\x00')
    built = fx.build_dwarf_sections(spec)
    if sections:
        built.update(sections)
    return fx.build_elf64(built)


def multi_hop_demo() -> None:
    heading('three objects, two link kinds, one chain')
    deep = _object('deep-type')
    mid = _object('mid', sections={
        '.gnu_debugaltlink': fx.gnu_debugaltlink('deep.dbg', b'\x01' * 20)})
    top = fx.build_elf64({'.gnu_debuglink': fx.gnu_debuglink(
        'mid.dbg', fx.crc32(mid))})
    shelf = Shelf({'top': top, 'mid.dbg': mid, 'deep.dbg': deep})
    session = TrustedDWARFSession(
        shelf.manifest(),
        {('top', 'mid.dbg'): 'mid.dbg',
         ('mid.dbg', 'deep.dbg'): 'deep.dbg'},
        shelf.fetch)
    with session:
        info = session.get_dwarf_info('top')
        print('verified ids :', session.verified_ids())
        print('DWARF owner  :', info.object_id)
        print('supplementary:', info.supplementary_dwarfinfo.object_id)


def diamond_demo() -> None:
    heading('diamond: two referrers, one shared target')
    shared = _object('shared-type')
    left = _object('left', sections={
        '.gnu_debugaltlink': fx.gnu_debugaltlink('shared.dbg', b'\x02' * 20)})
    right = _object('right', sections={
        '.gnu_debugaltlink': fx.gnu_debugaltlink('shared.dbg', b'\x03' * 20)})
    shelf = Shelf({'left': left, 'right': right, 'shared.dbg': shared})
    session = TrustedDWARFSession(
        shelf.manifest(),
        {('left', 'shared.dbg'): 'shared.dbg',
         ('right', 'shared.dbg'): 'shared.dbg'},
        shelf.fetch)
    with session:
        left_info = session.get_dwarf_info('left')
        right_info = session.get_dwarf_info('right')
        print('same object  :',
              left_info.supplementary_dwarfinfo is
              right_info.supplementary_dwarfinfo)
        print('fetch calls  :', shelf.fetch_calls)


def same_offsets_demo() -> None:
    heading('identical CU/DIE offsets, different objects')
    red = _object('red')
    blue = _object('blue')
    ref_red = _object('ref-red', sections={
        '.gnu_debugaltlink': fx.gnu_debugaltlink('red.dbg', b'\x04' * 20)})
    ref_blue = _object('ref-blue', sections={
        '.gnu_debugaltlink': fx.gnu_debugaltlink('blue.dbg', b'\x05' * 20)})
    shelf = Shelf({'ref-red': ref_red, 'ref-blue': ref_blue,
                   'red.dbg': red, 'blue.dbg': blue})
    session = TrustedDWARFSession(
        shelf.manifest(),
        {('ref-red', 'red.dbg'): 'red.dbg',
         ('ref-blue', 'blue.dbg'): 'blue.dbg'},
        shelf.fetch)
    with session:
        red_top = next(iter(
            session.get_dwarf_info('ref-red').supplementary_dwarfinfo
            .iter_CUs())).get_top_DIE()
        blue_top = next(iter(
            session.get_dwarf_info('ref-blue').supplementary_dwarfinfo
            .iter_CUs())).get_top_DIE()
        print(f'red  : object={red_top.object_id} offset=0x{red_top.offset:x} '
              f'name={red_top.attributes["DW_AT_name"].value!r}')
        print(f'blue : object={blue_top.object_id} offset=0x{blue_top.offset:x} '
              f'name={blue_top.attributes["DW_AT_name"].value!r}')
        print('distinguished:',
              red_top.offset == blue_top.offset
              and red_top.object_id != blue_top.object_id)


def cycle_demo() -> None:
    heading('cycle: report the chain, do not recurse')
    b_obj = _object('b', sections={
        '.gnu_debugaltlink': fx.gnu_debugaltlink('c.dbg', b'\x06' * 20)})
    c_obj = _object('c', sections={
        '.gnu_debugaltlink': fx.gnu_debugaltlink('b.dbg', b'\x07' * 20)})
    shelf = Shelf({'b.dbg': b_obj, 'c.dbg': c_obj})
    session = TrustedDWARFSession(
        shelf.manifest(),
        {('b.dbg', 'c.dbg'): 'c.dbg', ('c.dbg', 'b.dbg'): 'b.dbg'},
        shelf.fetch)
    show_error('b -> c -> b', lambda: session.get_dwarf_info('b.dbg'))


def tamper_demo() -> None:
    heading('tampering: digest and declared CRC are both enforced')
    good = _object('good')
    primary = fx.build_elf64({'.gnu_debuglink': fx.gnu_debuglink(
        'dbg', fx.crc32(good))})

    # 1. Bytes differ from the manifest.
    shelf = Shelf({'app': primary, 'dbg': good})
    manifest = shelf.manifest()
    shelf.blobs['dbg'] = good[:0x20] + bytes([good[0x20] ^ 0xff]) + good[0x21:]
    session = TrustedDWARFSession(
        manifest, {('app', 'dbg'): 'dbg'}, shelf.fetch)
    show_error('manifest digest mismatch',
               lambda: session.get_dwarf_info('app'))

    # 2. Manifest agrees with the tampered bytes, but the link's CRC says no.
    tampered = good[:0x20] + bytes([good[0x20] ^ 0xff]) + good[0x21:]
    shelf2 = Shelf({'app': primary, 'dbg': tampered})
    session2 = TrustedDWARFSession(
        shelf2.manifest(), {('app', 'dbg'): 'dbg'}, shelf2.fetch)
    show_error('link CRC mismatch (manifest agrees)',
               lambda: session2.get_dwarf_info('app'))

    # 3. No target-map edge: refuse, never open a file by name.
    shelf3 = Shelf({'app': primary, 'dbg': good})
    session3 = TrustedDWARFSession(shelf3.manifest(), {}, shelf3.fetch)
    show_error('unmapped link', lambda: session3.get_dwarf_info('app'))


def stability_demo() -> None:
    heading('source stability: closing/rewriting the original cannot help')
    target = _object('target')
    primary = _object('app', sections={
        '.gnu_debugaltlink': fx.gnu_debugaltlink('t.dbg', b'\x08' * 20)})
    shelf = Shelf({'app': primary, 't.dbg': target})
    session = TrustedDWARFSession(
        shelf.manifest(), {('app', 't.dbg'): 't.dbg'}, shelf.fetch)
    with session:
        info = session.get_dwarf_info('app')
        # Rewrite the supplier's bytes after verification.
        shelf.blobs['t.dbg'] = _object('replaced')
        top = next(iter(
            info.supplementary_dwarfinfo.iter_CUs())).get_top_DIE()
        print('name after rewrite:', top.attributes['DW_AT_name'].value,
              '(still the verified bytes)')


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    fixture_dir = Path(argv[1])
    if not fixture_dir.is_dir():
        print(f'not a directory: {fixture_dir}')
        return 2

    debuglink_demo(fixture_dir)
    altlink_demo(fixture_dir)
    multi_hop_demo()
    diamond_demo()
    same_offsets_demo()
    cycle_demo()
    tamper_demo()
    stability_demo()
    print('\nAll demonstrations completed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
