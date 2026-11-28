#-------------------------------------------------------------------------------
# elftools tests
#
# Trusted DWARF sessions: link resolution by identity, digest/CRC verification,
# multi-hop and diamond chains, cycle reporting, and provenance.
#
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

import hashlib
import io
import os
import tempfile
import unittest

from elftools.common.exceptions import ELFError, TrustedDWARFError
from elftools.elf.elffile import ELFFile
from elftools.elf.trusted_session import TrustedDWARFSession
from test import trusted_dwarf_fixtures as fx

FIXTURE_DIR = os.path.join('test', 'testfiles_for_unittests')


def _load(name: str) -> bytes:
    with open(os.path.join(FIXTURE_DIR, name), 'rb') as f:
        return f.read()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Corpus:
    """In-memory object store over the checked-in fixture files."""

    def __init__(self, *names: str, blobs: dict[str, bytes] | None = None):
        self.blobs: dict[str, bytes] = {name: _load(name) for name in names}
        if blobs:
            self.blobs.update(blobs)
        self.fetch_calls: list[str] = []

    @property
    def manifest(self) -> dict[str, str]:
        return {name: _sha(blob) for name, blob in self.blobs.items()}

    def fetch(self, object_id: str) -> io.BytesIO:
        self.fetch_calls.append(object_id)
        return io.BytesIO(self.blobs[object_id])

    def replace(self, object_id: str, data: bytes) -> None:
        """Swap bytes behind an id without touching the manifest."""
        self.blobs[object_id] = data


def _top(name_offset: int = 1, name_form: str = fx.FORM_STRP):
    return fx.DieSpec('DW_TAG_compile_unit', [(0x03, name_form, name_offset)])


def _build_object(
    strings: bytes,
    *,
    children: list[fx.DieSpec] | None = None,
    sections: dict[str, bytes] | None = None,
    name_offset: int = 1,
) -> bytes:
    top = fx.DieSpec(
        'DW_TAG_compile_unit',
        [(0x03, fx.FORM_STRP, name_offset)],
        children or [])
    spec = fx.DwarfSpec([fx.CuSpec(top)], strings)
    built = fx.build_dwarf_sections(spec)
    if sections:
        built.update(sections)
    return fx.build_elf64(built)


#-------------------------------------------------------------------------------
# Corpus-backed scenarios
#-------------------------------------------------------------------------------

class TestTrustedSessionRealFixtures(unittest.TestCase):
    def test_debuglink_is_followed_by_id(self):
        corpus = _Corpus('debuglink', 'debuglink.debug')
        session = TrustedDWARFSession(
            corpus.manifest,
            {('debuglink', 'debuglink.debug'): 'debuglink.debug'},
            corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs['debuglink']))
            dwarfinfo = elf.get_dwarf_info(trusted_session=session)

            names = {
                die.attributes['DW_AT_name'].value: die
                for cu in dwarfinfo.iter_CUs()
                for die in cu.iter_DIEs()
                if die.tag == 'DW_TAG_subprogram'
            }
            self.assertEqual(set(names), {b'main', b'printf', b'addNumbers'})
            for die in names.values():
                # DWARF comes from the linked object, and every DIE says so.
                self.assertEqual(die.object_id, 'debuglink.debug')
            self.assertEqual(session.verified_ids(),
                             ('debuglink', 'debuglink.debug'))
            self.assertEqual(
                [(e.referrer_id, e.link_name, e.section, e.target_id)
                 for e in session.edges],
                [('debuglink', 'debuglink.debug',
                  '.gnu_debuglink', 'debuglink.debug')])

    def test_gnudebugaltlink_strings_and_types(self):
        primary = 'test_gnudebugaltlink1.debug'
        common = 'test_gnudebugaltlink.common'
        corpus = _Corpus(primary, common)
        session = TrustedDWARFSession(
            corpus.manifest, {(primary, common): common}, corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs[primary]))
            dwarfinfo = elf.get_dwarf_info(trusted_session=session)
            self.assertIsNotNone(dwarfinfo.supplementary_dwarfinfo)

            alt_names = []
            for cu in dwarfinfo.iter_CUs():
                for die in cu.iter_DIEs():
                    attr = die.attributes.get('DW_AT_name')
                    if attr is not None and attr.form == 'DW_FORM_GNU_strp_alt':
                        alt_names.append((die, attr))
            self.assertTrue(alt_names)
            for die, attr in alt_names:
                self.assertEqual(die.object_id, primary)
                # The string came from the supplementary object, not us.
                self.assertEqual(attr.source_object_id, common)
                self.assertIsInstance(attr.value, bytes)

            # Resolve a type that crosses into the supplementary object.
            resolved = []
            for cu in dwarfinfo.iter_CUs():
                for die in cu.iter_DIEs():
                    attr = die.attributes.get('DW_AT_type')
                    if attr is not None and attr.form == 'DW_FORM_GNU_ref_alt':
                        target = die.get_DIE_from_attribute('DW_AT_type')
                        resolved.append((die, attr, target))
            self.assertTrue(resolved)
            for die, attr, target in resolved:
                self.assertEqual(die.reference_target('DW_AT_type'),
                                 (common, attr.raw_value))
                self.assertEqual(target.object_id, common)
                name = target.attributes.get('DW_AT_name')
                if name is not None and name.value is not None:
                    self.assertEqual(name.source_object_id, common)

    def test_debugsup_is_followed(self):
        primary = 'test_debugsup1.debug'
        common = 'test_debugsup.common'
        corpus = _Corpus(primary, common)
        session = TrustedDWARFSession(
            corpus.manifest, {(primary, common): common}, corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs[primary]))
            dwarfinfo = elf.get_dwarf_info(trusted_session=session)
            self.assertIsNotNone(dwarfinfo.supplementary_dwarfinfo)
            self.assertIn(common, session.verified_ids())
            self.assertEqual(session.declared_links(primary),
                             [('.debug_sup', common)])

    def test_two_referrers_sharing_a_name_resolve_by_referrer(self):
        # The two primary objects are byte-identical and both link to the same
        # name; each gets its own map entry (here to distinct ids holding the
        # same bytes, which the session must keep apart).
        primary = 'test_gnudebugaltlink1.debug'
        twin = 'test_gnudebugaltlink2.debug'
        common = 'test_gnudebugaltlink.common'
        corpus = _Corpus(primary, twin, common,
                         blobs={'common-copy': _load(common)})
        session = TrustedDWARFSession(
            corpus.manifest,
            {(primary, common): common,
             (twin, common): 'common-copy'},
            corpus.fetch)
        with session:
            elf_a = session.open_root(
                io.BytesIO(corpus.blobs[primary]), object_id=primary)
            elf_b = session.open_root(
                io.BytesIO(corpus.blobs[twin]), object_id=twin)
            info_a = elf_a.get_dwarf_info(trusted_session=session)
            info_b = elf_b.get_dwarf_info(trusted_session=session)
            self.assertEqual(info_a.supplementary_dwarfinfo.object_id, common)
            self.assertEqual(
                info_b.supplementary_dwarfinfo.object_id, 'common-copy')

            def first_alt_name(info):
                for cu in info.iter_CUs():
                    for die in cu.iter_DIEs():
                        attr = die.attributes.get('DW_AT_name')
                        if attr is not None and attr.form == 'DW_FORM_GNU_strp_alt':
                            return die, attr
                raise AssertionError('no supplementary name')

            die_a, attr_a = first_alt_name(info_a)
            die_b, attr_b = first_alt_name(info_b)
            self.assertEqual(attr_a.source_object_id, common)
            self.assertEqual(attr_b.source_object_id, 'common-copy')
            target_a = die_a.get_DIE_from_attribute('DW_AT_type') \
                if die_a.attributes.get('DW_AT_type') is not None else None
            if target_a is not None:
                self.assertEqual(target_a.object_id, common)

    def test_unmapped_supplementary_link_is_rejected_without_name_fallback(self):
        primary = 'test_gnudebugaltlink1.debug'
        common = 'test_gnudebugaltlink.common'
        corpus = _Corpus(primary, common)
        # Manifest knows both, but the target map has no edge.
        session = TrustedDWARFSession(corpus.manifest, {}, corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs[primary]))
            with self.assertRaises(TrustedDWARFError) as raised:
                elf.get_dwarf_info(trusted_session=session)
            self.assertIn(common, str(raised.exception))
            self.assertIn('refusing to open a file by name',
                          str(raised.exception))
            # The name was never fetched: only the root was.
            self.assertEqual(corpus.fetch_calls, [])
            self.assertEqual(session.verified_ids(), (primary,))

    def test_unmapped_debuglink_is_rejected(self):
        corpus = _Corpus('debuglink', 'debuglink.debug')
        session = TrustedDWARFSession(corpus.manifest, {}, corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs['debuglink']))
            with self.assertRaises(TrustedDWARFError) as raised:
                elf.get_dwarf_info(trusted_session=session)
            self.assertIn('debuglink.debug', str(raised.exception))
            self.assertIn('.gnu_debuglink', str(raised.exception))


#-------------------------------------------------------------------------------
# Digest verification
#-------------------------------------------------------------------------------

class TestTrustedSessionVerification(unittest.TestCase):
    def test_root_digest_mismatch(self):
        corpus = _Corpus('debuglink')
        manifest = corpus.manifest
        # Replace the root with different bytes but pass the expected id, so
        # the digest comparison is what fails.
        corpus.replace('debuglink', b'\x7fELF' + b'\x00' * 60)
        session = TrustedDWARFSession(manifest, {}, corpus.fetch)
        with self.assertRaises(TrustedDWARFError) as raised:
            session.open_root(io.BytesIO(corpus.blobs['debuglink']),
                              object_id='debuglink')
        self.assertEqual(raised.exception.object_id, 'debuglink')
        self.assertIn('SHA-256 mismatch', str(raised.exception))

    def test_linked_object_digest_mismatch_names_edge_and_chain(self):
        corpus = _Corpus('debuglink', 'debuglink.debug')
        manifest = corpus.manifest
        # Corrupt the linked object but leave the manifest claiming the old
        # bytes, so only the digest check can catch it.
        corpus.replace('debuglink.debug',
                       corpus.blobs['debuglink.debug'] + b'garbage')
        session = TrustedDWARFSession(
            manifest, {('debuglink', 'debuglink.debug'): 'debuglink.debug'},
            corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs['debuglink']))
            with self.assertRaises(TrustedDWARFError) as raised:
                elf.get_dwarf_info(trusted_session=session)
            exc = raised.exception
            self.assertEqual(exc.object_id, 'debuglink.debug')
            self.assertIn('SHA-256 mismatch', str(exc))
            self.assertIn('debuglink', str(exc))
            self.assertIn('.gnu_debuglink', str(exc))
            # Nothing from the failed object may be served.
            self.assertNotIn('debuglink.debug', session.verified_ids())
            self.assertNotIn('debuglink.debug', session._dwarfinfos)

    def test_missing_manifest_entry_for_target(self):
        corpus = _Corpus('debuglink', 'debuglink.debug')
        manifest = corpus.manifest
        del manifest['debuglink.debug']
        session = TrustedDWARFSession(
            manifest, {('debuglink', 'debuglink.debug'): 'debuglink.debug'},
            corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs['debuglink']))
            with self.assertRaises(TrustedDWARFError) as raised:
                elf.get_dwarf_info(trusted_session=session)
            self.assertEqual(raised.exception.object_id, 'debuglink.debug')
            self.assertIn('not in the manifest', str(raised.exception))

    def test_fetch_failure_is_wrapped_with_chain(self):
        corpus = _Corpus('debuglink')
        manifest = dict(corpus.manifest)
        manifest['debuglink.debug'] = '0' * 64

        def fetch(object_id: str):
            if object_id == 'debuglink.debug':
                raise FileNotFoundError('gone')
            return io.BytesIO(corpus.blobs[object_id])

        session = TrustedDWARFSession(
            manifest, {('debuglink', 'debuglink.debug'): 'debuglink.debug'},
            fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs['debuglink']))
            with self.assertRaises(TrustedDWARFError) as raised:
                elf.get_dwarf_info(trusted_session=session)
            self.assertIn('failed to fetch', str(raised.exception))
            self.assertIn('debuglink', str(raised.exception))

    def test_manifest_agreement_cannot_mask_debuglink_crc(self):
        # The manifest deliberately lists bytes whose digest is correct for
        # the *tampered* file, so only the CRC check declared by the link can
        # notice that the named file is not the one the link intends.
        corpus = _Corpus('debuglink', 'debuglink.debug')
        tampered = corpus.blobs['debuglink.debug'][:-5] + b'\xff' \
            + corpus.blobs['debuglink.debug'][-4:]
        corpus.replace('debuglink.debug', tampered)
        session = TrustedDWARFSession(
            corpus.manifest, {('debuglink', 'debuglink.debug'): 'debuglink.debug'},
            corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs['debuglink']))
            with self.assertRaises(TrustedDWARFError) as raised:
                elf.get_dwarf_info(trusted_session=session)
            self.assertIn('CRC32 mismatch', str(raised.exception))
            self.assertIn('.gnu_debuglink', str(raised.exception))


#-------------------------------------------------------------------------------
# Synthetic graph scenarios
#-------------------------------------------------------------------------------

def _simple_object(label: str, *, extra_sections=None, children=None) -> bytes:
    strings = b'\x00' + label.encode() + b'\x00'
    return _build_object(strings, children=children, sections=extra_sections)


class TestTrustedSessionGraphs(unittest.TestCase):
    def test_multi_hop_debuglink_then_altlink(self):
        # app --debuglink--> app.dbg --altlink--> shared.dbg
        # app and app.dbg both declare links, so the session must chain them
        # rather than stop at the first hop.
        shared = _simple_object('deep-type')
        app_dwarf = _build_object(
            b'\x00app\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'shared.dbg', b'\x11' * 20)})
        app = fx.build_elf64({'.gnu_debuglink': fx.gnu_debuglink(
            'app.dbg', fx.crc32(app_dwarf))})
        corpus = _Corpus(blobs={
            'app': app, 'app.dbg': app_dwarf, 'shared.dbg': shared})
        targets = {
            ('app', 'app.dbg'): 'app.dbg',
            ('app.dbg', 'shared.dbg'): 'shared.dbg',
        }
        session = TrustedDWARFSession(corpus.manifest, targets, corpus.fetch)
        with session:
            info = session.get_dwarf_info('app')
            self.assertEqual(info.object_id, 'app.dbg')
            self.assertEqual(
                info.supplementary_dwarfinfo.object_id, 'shared.dbg')
            self.assertEqual(session.verified_ids(),
                             ('app', 'app.dbg', 'shared.dbg'))
            self.assertEqual(
                [(e.referrer_id, e.link_name, e.section, e.target_id)
                 for e in session.edges],
                [('app', 'app.dbg', '.gnu_debuglink', 'app.dbg'),
                 ('app.dbg', 'shared.dbg', '.gnu_debugaltlink', 'shared.dbg')])
            self.assertEqual(session.declared_links('app'),
                             [('.gnu_debuglink', 'app.dbg')])
            self.assertEqual(session.declared_links('app.dbg'),
                             [('.gnu_debugaltlink', 'shared.dbg')])

    def test_missing_intermediate_edge_is_rejected_at_its_hop(self):
        # app -> app.dbg is mapped, app.dbg -> shared.dbg is not. The failure
        # names the second edge, not the first.
        shared = _simple_object('deep-type')
        app_dwarf = _build_object(
            b'\x00app\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'shared.dbg', b'\x11' * 20)})
        app = fx.build_elf64({'.gnu_debuglink': fx.gnu_debuglink(
            'app.dbg', fx.crc32(app_dwarf))})
        corpus = _Corpus(blobs={
            'app': app, 'app.dbg': app_dwarf, 'shared.dbg': shared})
        session = TrustedDWARFSession(
            corpus.manifest, {('app', 'app.dbg'): 'app.dbg'}, corpus.fetch)
        with session:
            with self.assertRaises(TrustedDWARFError) as raised:
                session.get_dwarf_info('app')
            message = str(raised.exception)
            self.assertIn('refusing to open a file by name', message)
            self.assertIn('shared.dbg', message)
            self.assertIn('.gnu_debugaltlink', message)
            # The mapped first hop was verified; the unmapped one never was.
            self.assertEqual(session.verified_ids(), ('app', 'app.dbg'))

    def test_three_hop_chain_with_diamond(self):
        # types.dbg is reached by two different edges: from app.dbg directly
        # and from types2.dbg. Both referrers use different link names.
        types = _simple_object('shared-type')
        second = _simple_object('second-type')
        app_dwarf = _build_object(
            b'\x00app\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'types.dbg', b'\x01' * 20)})
        mid_dwarf = _build_object(
            b'\x00mid\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'types.dbg', b'\x02' * 20)})
        # app has a debuglink to app.dbg; app.dbg has an altlink to types.dbg.
        # mid is a second root whose altlink reaches the same types.dbg.
        app = fx.build_elf64({'.gnu_debuglink': fx.gnu_debuglink(
            'app.dbg', fx.crc32(app_dwarf))})
        corpus = _Corpus(blobs={
            'app': app, 'app.dbg': app_dwarf,
            'mid': mid_dwarf, 'types.dbg': types, 'second': second,
        })
        targets = {
            ('app', 'app.dbg'): 'app.dbg',
            ('app.dbg', 'types.dbg'): 'types.dbg',
            ('mid', 'types.dbg'): 'types.dbg',
        }
        session = TrustedDWARFSession(corpus.manifest, targets, corpus.fetch)
        with session:
            app_elf = session.open_root(io.BytesIO(corpus.blobs['app']))
            app_info = app_elf.get_dwarf_info(trusted_session=session)
            mid_elf = session.open_root(io.BytesIO(corpus.blobs['mid']))
            mid_info = mid_elf.get_dwarf_info(trusted_session=session)

            self.assertIs(app_info.supplementary_dwarfinfo,
                          mid_info.supplementary_dwarfinfo)
            self.assertEqual(
                session.verified_ids(),
                ('app', 'app.dbg', 'types.dbg', 'mid'))
            self.assertEqual(len(session.edges), 3)

    def test_multi_hop_debuglink_chain(self):
        # app --debuglink--> mid.dbg --debuglink--> final.dbg, where only the
        # last hop carries DWARF. Each hop's CRC is checked against the next.
        leaf = _simple_object('leaf')
        mid = fx.build_elf64({'.gnu_debuglink': fx.gnu_debuglink(
            'final.dbg', fx.crc32(leaf))})
        app = fx.build_elf64({'.gnu_debuglink': fx.gnu_debuglink(
            'mid.dbg', fx.crc32(mid))})
        corpus = _Corpus(blobs={'app': app, 'mid.dbg': mid, 'final.dbg': leaf})
        targets = {
            ('app', 'mid.dbg'): 'mid.dbg',
            ('mid.dbg', 'final.dbg'): 'final.dbg',
        }
        session = TrustedDWARFSession(corpus.manifest, targets, corpus.fetch)
        with session:
            info = session.get_dwarf_info('app')
            self.assertEqual(info.object_id, 'final.dbg')
            top = next(iter(info.iter_CUs())).get_top_DIE()
            self.assertEqual(top.object_id, 'final.dbg')
            self.assertEqual(top.attributes['DW_AT_name'].value, b'leaf')
            self.assertEqual(session.verified_ids(),
                             ('app', 'mid.dbg', 'final.dbg'))
            self.assertEqual(
                [(e.referrer_id, e.link_name, e.section, e.target_id)
                 for e in session.edges],
                [('app', 'mid.dbg', '.gnu_debuglink', 'mid.dbg'),
                 ('mid.dbg', 'final.dbg', '.gnu_debuglink', 'final.dbg')])

    def test_cycle_reports_full_chain(self):
        # a -> b -> c -> b: the cycle closes on b.
        b_dwarf = _build_object(
            b'\x00b\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'c.dbg', b'\x03' * 20)})
        c_dwarf = _build_object(
            b'\x00c\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'b.dbg', b'\x04' * 20)})
        corpus = _Corpus(blobs={'b.dbg': b_dwarf, 'c.dbg': c_dwarf})
        targets = {
            ('b.dbg', 'c.dbg'): 'c.dbg',
            ('c.dbg', 'b.dbg'): 'b.dbg',
        }
        session = TrustedDWARFSession(corpus.manifest, targets, corpus.fetch)
        with session:
            with self.assertRaises(TrustedDWARFError) as raised:
                session.get_dwarf_info('b.dbg')
            message = str(raised.exception)
            self.assertIn('cyclic', message)
            # Both objects in the loop appear in order.
            self.assertLess(message.index('b.dbg'), message.index('c.dbg'))
            self.assertIn('b.dbg -> c.dbg -> b.dbg', message)

    def test_self_link_cycle_is_reported(self):
        self_dwarf = _build_object(
            b'\x00self\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'self.dbg', b'\x05' * 20)})
        corpus = _Corpus(blobs={'self.dbg': self_dwarf})
        session = TrustedDWARFSession(
            corpus.manifest, {('self.dbg', 'self.dbg'): 'self.dbg'},
            corpus.fetch)
        with session:
            with self.assertRaises(TrustedDWARFError) as raised:
                session.get_dwarf_info('self.dbg')
            self.assertIn('cyclic', str(raised.exception))

    def test_same_cu_and_die_offsets_stay_distinct(self):
        # Two referenced objects with identical CU/DIE layout: same offsets,
        # different bytes. Alternating traversal must never mix them, and a
        # cross-object type reference in each must land in its own target.
        # Equal-length labels keep every string at the same offset, so the
        # two objects are byte-layout-identical except for the label bytes.
        strings_a = b'\x00red\x00Abcd\x00'
        strings_b = b'\x00blu\x00Efgh\x00'
        # Equal-length labels keep every string at the same offset, so the
        # two objects are byte-layout-identical except for the label bytes.
        strings_a = b'\x00red\x00Abcd\x00'
        strings_b = b'\x00blu\x00Efgh\x00'

        # Each referenced object declares a typedef whose DW_AT_type points
        # (unit-relative) at a base type in its own .debug_info. Both objects
        # place that base type at the same section offset.
        def referenced(strings: bytes, type_name_off: int,
                       base_off: int) -> bytes:
            base = fx.DieSpec(
                'DW_TAG_base_type',
                [(0x03, fx.FORM_STRP, type_name_off),
                 (0x0b, fx.FORM_DATA1, 4),
                 (0x3e, fx.FORM_DATA1, 5)])
            typedef = fx.DieSpec(
                'DW_TAG_typedef',
                [(0x03, fx.FORM_STRP, 1),
                 (0x49, fx.FORM_REF_UDATA, base_off)])
            return _build_object(strings, children=[typedef, base])

        # Discover the base type's section offset once; both objects are
        # structurally identical and therefore share it.
        probe = referenced(strings_a, 5, 0)
        probe_info = ELFFile(io.BytesIO(probe)).get_dwarf_info()
        probe_cu = next(iter(probe_info.iter_CUs()))
        probe_top = probe_cu.get_top_DIE()
        typedef_probe = next(probe_top.iter_children())
        base_off = typedef_probe.offset + typedef_probe.size - probe_cu.cu_offset
        a = referenced(strings_a, 5, base_off)
        b = referenced(strings_b, 5, base_off)
        # Both are built identically, so their DIE offsets coincide.
        self.assertEqual(len(a), len(b))

        referrer = _build_object(
            b'\x00ref\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'a.dbg', b'\x06' * 20)})
        referrer_b = _build_object(
            b'\x00refb\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'b.dbg', b'\x07' * 20)})
        corpus = _Corpus(blobs={
            'ref': referrer, 'refb': referrer_b, 'a.dbg': a, 'b.dbg': b})
        targets = {('ref', 'a.dbg'): 'a.dbg', ('refb', 'b.dbg'): 'b.dbg'}
        session = TrustedDWARFSession(corpus.manifest, targets, corpus.fetch)
        with session:
            info_a = session.get_dwarf_info('ref')
            info_b = session.get_dwarf_info('refb')
            top_a = next(iter(info_a.iter_CUs())).get_top_DIE()
            top_b = next(iter(info_b.iter_CUs())).get_top_DIE()

            # The top DIEs of the referrers are at the same offset but are
            # different objects.
            self.assertEqual(top_a.offset, top_b.offset)
            self.assertEqual(top_a.object_id, 'ref')
            self.assertEqual(top_b.object_id, 'refb')

            sup_a = next(iter(
                info_a.supplementary_dwarfinfo.iter_CUs())).get_top_DIE()
            sup_b = next(iter(
                info_b.supplementary_dwarfinfo.iter_CUs())).get_top_DIE()
            self.assertEqual(sup_a.offset, sup_b.offset)
            self.assertEqual(sup_a.object_id, 'a.dbg')
            self.assertEqual(sup_b.object_id, 'b.dbg')
            self.assertEqual(sup_a.attributes['DW_AT_name'].value, b'red')
            self.assertEqual(sup_b.attributes['DW_AT_name'].value, b'blu')

            # Walk one child of each; identical offsets, distinct DIEs/names.
            typedef_a = next(sup_a.iter_children())
            typedef_b = next(sup_b.iter_children())
            self.assertEqual(typedef_a.offset, typedef_b.offset)
            self.assertEqual(typedef_a.object_id, 'a.dbg')
            self.assertEqual(typedef_b.object_id, 'b.dbg')
            self.assertEqual(typedef_a.attributes['DW_AT_name'].value, b'red')
            self.assertEqual(typedef_b.attributes['DW_AT_name'].value, b'blu')

            # The typedef's DW_AT_type resolves inside its own object to the
            # base type, whose name differs between the two objects even
            # though every offset is identical.
            target_a = typedef_a.get_DIE_from_attribute('DW_AT_type')
            target_b = typedef_b.get_DIE_from_attribute('DW_AT_type')
            self.assertEqual(target_a.offset, target_b.offset)
            self.assertEqual(target_a.tag, 'DW_TAG_base_type')
            self.assertEqual(target_b.tag, 'DW_TAG_base_type')
            self.assertEqual(target_a.object_id, 'a.dbg')
            self.assertEqual(target_b.object_id, 'b.dbg')
            name_a = target_a.attributes['DW_AT_name']
            name_b = target_b.attributes['DW_AT_name']
            self.assertEqual(name_a.value, b'Abcd')
            self.assertEqual(name_b.value, b'Efgh')
            self.assertEqual(name_a.source_object_id, 'a.dbg')
            self.assertEqual(name_b.source_object_id, 'b.dbg')
            self.assertEqual(
                typedef_a.reference_target('DW_AT_type'),
                ('a.dbg', target_a.offset))
            self.assertEqual(
                typedef_b.reference_target('DW_AT_type'),
                ('b.dbg', target_b.offset))

            # Interleave both CUs' DIEs in lockstep; caches must not cross.
            stream_a = list(next(iter(
                info_a.supplementary_dwarfinfo.iter_CUs())).iter_DIEs())
            stream_b = list(next(iter(
                info_b.supplementary_dwarfinfo.iter_CUs())).iter_DIEs())
            self.assertEqual(len(stream_a), len(stream_b))
            for die_a, die_b in zip(stream_a, stream_b):
                self.assertEqual(die_a.offset, die_b.offset)
                self.assertIsNot(die_a, die_b)
                self.assertEqual(die_a.object_id, 'a.dbg')
                self.assertEqual(die_b.object_id, 'b.dbg')
                value_a = die_a.attributes.get('DW_AT_name')
                value_b = die_b.attributes.get('DW_AT_name')
                if value_a is not None:
                    self.assertNotEqual(value_a.value, value_b.value)

    def test_follow_links_controls_trusted_following(self):
        primary = 'test_gnudebugaltlink1.debug'
        common = 'test_gnudebugaltlink.common'
        corpus = _Corpus(primary, common)
        session = TrustedDWARFSession(
            corpus.manifest, {(primary, common): common}, corpus.fetch)
        with session:
            elf = session.open_root(io.BytesIO(corpus.blobs[primary]))
            info = elf.get_dwarf_info(
                follow_links=False, trusted_session=session)
            self.assertIsNone(info.supplementary_dwarfinfo)
            # The supplementary object was never fetched.
            self.assertEqual(session.verified_ids(), (primary,))
            self.assertEqual(corpus.fetch_calls, [])
            # Imported units stay as they are, as in the untrusted path.
            self.assertTrue(any(
                die.tag == 'DW_TAG_imported_unit'
                for cu in info.iter_CUs() for die in cu.iter_DIE_children(
                    cu.get_top_DIE())))

    def test_provenance_api(self):
        primary = 'test_gnudebugaltlink1.debug'
        common = 'test_gnudebugaltlink.common'
        corpus = _Corpus(primary, common)
        session = TrustedDWARFSession(
            corpus.manifest, {(primary, common): common}, corpus.fetch)
        with session:
            info = session.get_dwarf_info(primary)
            self.assertEqual(info.object_id, primary)
            self.assertEqual(
                info.supplementary_dwarfinfo.object_id, common)
            for cu in info.iter_CUs():
                for die in cu.iter_DIEs():
                    self.assertEqual(die.object_id, primary)
                    self.assertEqual(die.section_name, '.debug_info')
                    attrs = die.attributes
                    sup_name = attrs.get('DW_AT_name')
                    if sup_name is None or sup_name.form != 'DW_FORM_GNU_strp_alt':
                        continue
                    source, offset = die.attribute_source('DW_AT_name')
                    self.assertEqual(source, common)
                    self.assertEqual(offset, sup_name.raw_value)
                    # The API agrees with the section read.
                    value, obj, raw = (
                        info.supplementary_dwarfinfo.get_string_with_provenance(
                            sup_name.raw_value))
                    self.assertEqual(value, sup_name.value)
                    self.assertEqual(obj, common)
                    self.assertEqual(raw, sup_name.raw_value)
                    return
            self.fail('no supplementary name found')

        debug = _simple_object('crc-target')
        primary = fx.build_elf64({
            '.gnu_debuglink': fx.gnu_debuglink(
                'crc.dbg', fx.crc32(debug) ^ 0xdeadbeef),
        })
        corpus = _Corpus(blobs={'crc': primary, 'crc.dbg': debug})
        session = TrustedDWARFSession(
            corpus.manifest, {('crc', 'crc.dbg'): 'crc.dbg'}, corpus.fetch)
        with session:
            with self.assertRaises(TrustedDWARFError) as raised:
                session.get_dwarf_info('crc')
            self.assertIn('CRC32 mismatch', str(raised.exception))
            self.assertIn('crc.dbg', str(raised.exception))

    def test_debuglink_target_with_own_dwarf_is_not_redirected(self):
        # A non-stripped binary may carry .gnu_debuglink yet have DWARF of its
        # own. Following the link would silently discard that DWARF.
        own = _build_object(
            b'\x00own-dwarf\x00',
            sections={'.gnu_debuglink': fx.gnu_debuglink(
                'other.dbg', 0x12345678)})
        corpus = _Corpus(blobs={'own': own})
        session = TrustedDWARFSession(
            corpus.manifest, {('own', 'other.dbg'): 'does-not-exist'},
            corpus.fetch)
        with session:
            info = session.get_dwarf_info('own')
            self.assertEqual(info.object_id, 'own')
            top = next(iter(info.iter_CUs())).get_top_DIE()
            self.assertEqual(top.attributes['DW_AT_name'].value, b'own-dwarf')
            # The unmapped name was never consulted or fetched.
            self.assertEqual(session.verified_ids(), ('own',))

    def test_declared_links_does_not_fetch(self):
        primary = 'test_gnudebugaltlink1.debug'
        common = 'test_gnudebugaltlink.common'
        corpus = _Corpus(primary, common)
        session = TrustedDWARFSession(
            corpus.manifest, {(primary, common): common}, corpus.fetch)
        with session:
            session.open_root(io.BytesIO(corpus.blobs[primary]))
            # declared_links inspects the root only; it must not pull the
            # supplementary object.
            self.assertEqual(session.declared_links(primary),
                             [('.gnu_debugaltlink', common)])
            self.assertEqual(session.verified_ids(), (primary,))
            # Asking for the debug info does fetch it.
            session.get_dwarf_info(primary)
            self.assertIn(common, session.verified_ids())

    def test_cycle_is_detected_after_partial_expansion(self):
        # Expanding b follows c; c links back to b, which is already on the
        # expansion stack. The cycle must be caught with the concrete loop.
        # (A single object follows at most one link, so long cycles always
        # pass through several objects; the diamond case is covered by the
        # two-root sharing test.)
        b_dwarf = _build_object(
            b'\x00b\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'c.dbg', b'\x21' * 20)})
        c_dwarf = _build_object(
            b'\x00c\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'b.dbg', b'\x22' * 20)})
        corpus = _Corpus(blobs={'b.dbg': b_dwarf, 'c.dbg': c_dwarf})
        targets = {('b.dbg', 'c.dbg'): 'c.dbg', ('c.dbg', 'b.dbg'): 'b.dbg'}
        session = TrustedDWARFSession(corpus.manifest, targets, corpus.fetch)
        with session:
            with self.assertRaises(TrustedDWARFError) as raised:
                session.get_dwarf_info('b.dbg')
            self.assertIn('cyclic', str(raised.exception))
            self.assertIn('b.dbg -> c.dbg -> b.dbg', str(raised.exception))


#-------------------------------------------------------------------------------
# Source stability and fresh sessions
#-------------------------------------------------------------------------------

class TestTrustedSessionSourceStability(unittest.TestCase):
    def test_closing_original_stream_keeps_verified_bytes(self):
        alt_dwarf = _simple_object('stable-type')
        primary = _build_object(
            b'\x00stable\x00',
            sections={'.gnu_debugaltlink': fx.gnu_debugaltlink(
                'stable.dbg', b'\x08' * 20)})
        corpus = _Corpus(blobs={'stable': primary, 'stable.dbg': alt_dwarf})
        streams = {'stable': io.BytesIO(primary),
                   'stable.dbg': io.BytesIO(alt_dwarf)}

        def fetch(object_id: str):
            return streams[object_id]

        session = TrustedDWARFSession(
            corpus.manifest, {('stable', 'stable.dbg'): 'stable.dbg'}, fetch)
        with session:
            elf = session.open_root(streams['stable'])
            info = elf.get_dwarf_info(trusted_session=session)
            # Close the caller's root stream and the supplier's linked stream.
            streams['stable'].close()
            streams['stable.dbg'].close()

            # Parsing a DIE that was never touched before must still work,
            # from the captured bytes.
            sup_top = next(iter(
                info.supplementary_dwarfinfo.iter_CUs())).get_top_DIE()
            self.assertEqual(sup_top.attributes['DW_AT_name'].value,
                             b'stable-type')
            self.assertEqual(sup_top.object_id, 'stable.dbg')

    def test_fresh_session_rediscovers_replaced_content(self):
        debug_v1 = _simple_object('v1')
        primary = fx.build_elf64({
            '.gnu_debuglink': fx.gnu_debuglink(
                'swap.dbg', fx.crc32(debug_v1)),
        })
        corpus = _Corpus(blobs={'swap': primary, 'swap.dbg': debug_v1})
        manifest = corpus.manifest

        session = TrustedDWARFSession(
            manifest, {('swap', 'swap.dbg'): 'swap.dbg'}, corpus.fetch)
        with session:
            info = session.get_dwarf_info('swap')
            top = next(iter(info.iter_CUs())).get_top_DIE()
            self.assertEqual(top.attributes['DW_AT_name'].value, b'v1')

        # The linked object is replaced on disk with different, CRC-valid
        # bytes but the manifest still describes v1.
        debug_v2 = _simple_object('v2')
        corpus.replace('swap', fx.build_elf64({
            '.gnu_debuglink': fx.gnu_debuglink(
                'swap.dbg', fx.crc32(debug_v2)),
        }))
        corpus.replace('swap.dbg', debug_v2)

        session2 = TrustedDWARFSession(
            manifest, {('swap', 'swap.dbg'): 'swap.dbg'}, corpus.fetch)
        with session2:
            with self.assertRaises(TrustedDWARFError) as raised:
                session2.get_dwarf_info('swap')
            self.assertIn('SHA-256 mismatch', str(raised.exception))

        # A manifest rebuilt from the new bytes accepts them; a fresh session
        # always re-fetches rather than trusting a global cache.
        session3 = TrustedDWARFSession(
            corpus.manifest, {('swap', 'swap.dbg'): 'swap.dbg'}, corpus.fetch)
        with session3:
            info = session3.get_dwarf_info('swap')
            top = next(iter(info.iter_CUs())).get_top_DIE()
            self.assertEqual(top.attributes['DW_AT_name'].value, b'v2')

    def test_object_id_flows_from_elffile_to_dwarfinfo(self):
        # A trusted session binds object ids to ELFFile; normal construction
        # leaves it None. DWARFInfo and DIE inherit whichever is set.
        plain = _simple_object('plain')
        elf = ELFFile(io.BytesIO(plain))
        self.assertIsNone(elf.object_id)
        self.assertIsNone(elf.get_dwarf_info().object_id)

        tagged = ELFFile(io.BytesIO(plain), object_id='tagged')
        info = tagged.get_dwarf_info()
        self.assertEqual(info.object_id, 'tagged')
        top = next(iter(info.iter_CUs())).get_top_DIE()
        self.assertEqual(top.object_id, 'tagged')
        self.assertEqual(top.section_name, '.debug_info')

    def test_open_root_infers_unique_id_but_rejects_ambiguous(self):
        obj = _simple_object('solo')
        manifest = {'solo': _sha(obj)}
        session = TrustedDWARFSession(manifest, {}, lambda i: io.BytesIO(obj))
        with session:
            elf = session.open_root(io.BytesIO(obj))
            self.assertEqual(elf.object_id, 'solo')

        # Two identical blobs under different ids cannot be attributed.
        manifest2 = {'a': _sha(obj), 'b': _sha(obj)}
        session2 = TrustedDWARFSession(manifest2, {}, lambda i: io.BytesIO(obj))
        with session2:
            with self.assertRaises(TrustedDWARFError) as raised:
                session2.open_root(io.BytesIO(obj))
            self.assertIn('several manifest ids', str(raised.exception))
            # An explicit id resolves the ambiguity.
            elf = session2.open_root(io.BytesIO(obj), object_id='b')
            self.assertEqual(elf.object_id, 'b')


#-------------------------------------------------------------------------------
# Backwards compatibility
#-------------------------------------------------------------------------------

class TestSessionlessSemanticsUnchanged(unittest.TestCase):
    def test_follow_links_still_uses_named_loader(self):
        # The fixture's stream_loader accepts only 'debuglink.debug'; that the
        # historical path still opens it by name is the behaviour being kept.
        loaded = []

        def loader(name: str):
            loaded.append(name)
            return io.BytesIO(_load(name))

        with open(os.path.join(FIXTURE_DIR, 'debuglink'), 'rb') as f:
            elf = ELFFile(f, stream_loader=loader)
            info = elf.get_dwarf_info(follow_links=True)
            names = {
                die.attributes['DW_AT_name'].value
                for cu in info.iter_CUs()
                for die in cu.iter_DIEs()
                if die.tag == 'DW_TAG_subprogram'
            }
            self.assertEqual(names, {b'main', b'printf', b'addNumbers'})
            self.assertEqual(loaded, ['debuglink.debug'])
            # Session-less DIEs carry no trusted identity.
            self.assertIsNone(info.object_id)

    def test_follow_links_false_does_not_open_links(self):
        def loader(name: str):  # pragma: no cover - must not be called
            raise AssertionError(f'unexpected load of {name}')

        with open(os.path.join(FIXTURE_DIR, 'test_gnudebugaltlink1.debug'),
                  'rb') as f:
            elf = ELFFile(f, stream_loader=loader)
            info = elf.get_dwarf_info(follow_links=False)
            self.assertIsNone(info.supplementary_dwarfinfo)
            self.assertTrue(any(
                die.tag == 'DW_TAG_imported_unit'
                for cu in info.iter_CUs() for die in cu.iter_DIEs()))

    def test_relative_loader_still_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = os.path.join(tmpdir, 'bin', 'sample.elf')
            os.makedirs(os.path.dirname(base))
            loader = ELFFile.make_relative_loader(base)
            with self.assertRaisesRegex(ELFError, 'escapes'):
                loader('../outside.debug')


if __name__ == '__main__':
    unittest.main()
