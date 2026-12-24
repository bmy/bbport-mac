# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""The update folder rules (the runtime's find_update_dir) and preparation from it."""
from paths import ROOT  # noqa: F401  (adds scripts/ to sys.path)
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import game_files
import prepare
from test_game_check import param_sfo


def game_elf(code=b'\xc3' * 16):
    """A plain ELF64 with one load segment, a dynamic segment and an empty lib metadata blob:
    enough for prepare.py (tests/shortcuts of test_prepare.py)."""
    data = bytearray(0x1100)
    struct.pack_into('<16sHHIQQQIHHHHHH', data, 0, b'\x7fELF\x02\x01\x01\x09', 2, 62, 1, 0,
                     64, 0, 0, 64, 56, 3, 0, 0, 0)
    struct.pack_into('<IIQQQQQQ', data, 64, 1, 5, 0x1000, 0, 0, 16, 16, 0x1000)
    struct.pack_into('<IIQQQQQQ', data, 120, 2, 4, 0x200, 0x200, 0, 0xa0, 0xa0, 8)
    struct.pack_into('<IIQQQQQQ', data, 176, 0x61000000, 4, 0x300, 0x300, 0, 0x40, 0, 16)
    for i, (tag, value) in enumerate(((0x61000029, 0), (0x6100002d, 0), (0x6100002f, 0),
                                      (0x61000031, 0), (0x61000035, 0), (0x61000037, 0),
                                      (0x61000039, 0), (0x6100003f, 0), (0, 0))):
        struct.pack_into('<QQ', data, 0x200 + 16 * i, tag, value)
    data[0x1000:0x1000 + len(code)] = code
    return bytes(data)


def param_sfo_bytes(title='CUSA03173', version='01.09'):
    return param_sfo({'APP_VER': version, 'TITLE_ID': title})


class UpdateDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / 'CUSA03173'
        self.base.mkdir()

    def folder(self, name):
        path = Path(self.tmp.name) / name
        path.mkdir()
        return path

    def test_explicit_update_dir_wins(self):
        update = self.folder('elsewhere')
        self.assertEqual(game_files.update_dir(self.base, {'BB_UPDATE_DIR': str(update)}), update)

    def test_a_missing_explicit_dir_does_not_fall_back_to_autodiscovery(self):
        self.folder('CUSA03173-UPDATE')
        self.assertIsNone(game_files.update_dir(self.base, {'BB_UPDATE_DIR': str(Path(self.tmp.name) / 'no')}))

    def test_an_empty_explicit_dir_means_autodiscovery(self):
        update = self.folder('CUSA03173-UPDATE')
        self.assertEqual(game_files.update_dir(self.base, {'BB_UPDATE_DIR': ''}), update)

    def test_autodiscovery_order(self):
        for suffix in ('-update', '-patch', '-PATCH', '-UPDATE'):
            self.folder(f'CUSA03173{suffix}')
        self.assertEqual(game_files.update_dir(self.base, {}),
                         Path(self.tmp.name) / 'CUSA03173-UPDATE')

    def test_autodiscovery_beside_bb_game_dir_not_the_mod_overlay(self):
        self.folder('CUSA03173-UPDATE')
        overlay = self.folder('mod-game-abc')
        self.assertEqual(game_files.update_dir(overlay, {'BB_GAME_DIR': str(self.base)}),
                         Path(self.tmp.name) / 'CUSA03173-UPDATE')

    def test_no_update_folder(self):
        self.assertIsNone(game_files.update_dir(self.base, {}))

    def test_an_explicit_none_ignores_the_environment(self):
        update = self.folder('CUSA03173-UPDATE')
        (self.base / 'a.txt').write_text('base')
        files = game_files.GameFiles(self.base, update=None, env={'BB_UPDATE_DIR': str(update)})
        self.assertIsNone(files.update)
        self.assertEqual(files.path('a.txt'), self.base / 'a.txt')

    def test_every_file_falls_back_to_the_base_game(self):
        update = self.folder('CUSA03173-UPDATE')
        (self.base / 'a.txt').write_text('base a')
        (self.base / 'b.txt').write_text('base b')
        (update / 'a.txt').write_text('update a')
        files = game_files.GameFiles(self.base, update=update)
        self.assertEqual(files.read_bytes('a.txt'), b'update a')
        self.assertEqual(files.read_bytes('b.txt'), b'base b')
        self.assertFalse(files.is_file('missing.txt'))

    def test_directory_listing_and_walk_merge_with_the_update_winning(self):
        update = self.folder('CUSA03173-UPDATE')
        (self.base / 'dvdroot_ps4' / 'map').mkdir(parents=True)
        (update / 'dvdroot_ps4' / 'map').mkdir(parents=True)
        (self.base / 'dvdroot_ps4/map/a.dcx').write_bytes(b'base a')
        (self.base / 'dvdroot_ps4/map/b.dcx').write_bytes(b'base b')
        (update / 'dvdroot_ps4/map/a.dcx').write_bytes(b'update a')
        (update / 'dvdroot_ps4/map/c.dcx').write_bytes(b'update c')
        files = game_files.GameFiles(self.base, update=update)
        walked = {relative.as_posix(): path.read_bytes() for relative, path in files.walk('dvdroot_ps4')}
        self.assertEqual(walked, {'dvdroot_ps4/map/a.dcx': b'update a',
                                  'dvdroot_ps4/map/b.dcx': b'base b',
                                  'dvdroot_ps4/map/c.dcx': b'update c'})
        self.assertEqual(files.list_dir('dvdroot_ps4/map'), ['a.dcx', 'b.dcx', 'c.dcx'])
        (self.base / 'sce_module').mkdir()
        (update / 'sce_module').mkdir()
        (self.base / 'sce_module/libc.prx').write_bytes(b'base')
        (update / 'sce_module/libFios2.prx').write_bytes(b'update')
        self.assertEqual(files.list_dir('sce_module'), ['libc.prx', 'libFios2.prx'])

    def test_command_line(self):
        update = self.folder('CUSA03173-UPDATE')
        with mock.patch.dict(os.environ, {'BB_UPDATE_DIR': '', 'BB_GAME_DIR': ''}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(game_files.main(['game_files.py', '--update-dir', str(self.base)]), 0)
            self.assertEqual(out.getvalue().strip(), str(update))
            (update / 'eboot.bin').write_bytes(b'x')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(game_files.main(['game_files.py', '--find', str(self.base), 'eboot.bin']), 0)
            self.assertEqual(out.getvalue().strip(), str(update / 'eboot.bin'))
            self.assertEqual(game_files.main(['game_files.py', '--find', str(self.base), 'missing']), 1)


class PrepareFromUpdateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / 'CUSA03173'
        self.update = Path(f'{self.base}-UPDATE')
        (self.base / 'dvdroot_ps4' / 'chr').mkdir(parents=True)
        (self.base / 'dvdroot_ps4/chr/a.dcx').write_bytes(b'base')
        (self.base / 'sce_module').mkdir()
        self.libc = game_elf()
        (self.base / 'sce_module/libc.prx').write_bytes(self.libc)
        (self.base / 'sce_sys').mkdir()
        (self.base / 'sce_sys/param.sfo').write_bytes(param_sfo_bytes(version='01.00'))
        self.out = Path(self.tmp.name) / 'out'
        self.env = {'BB_UPDATE_DIR': str(self.update)}

    def prepare(self):
        with mock.patch.dict(os.environ, self.env), \
                mock.patch.object(prepare.game_check, 'problem', return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            prepare.prepare(self.base, self.out)
        return json.loads((self.out / 'analysis.json').read_text(encoding='utf-8'))

    def test_preparation_reads_eboot_sce_module_and_param_sfo_from_the_update(self):
        self.update.mkdir()
        self.eboot = game_elf(b'\xc3' * 16)
        (self.update / 'eboot.bin').write_bytes(self.eboot)
        (self.update / 'sce_module').mkdir()
        (self.update / 'sce_module/libc.prx').write_bytes(self.libc)
        (self.update / 'sce_sys').mkdir()
        (self.update / 'sce_sys/param.sfo').write_bytes(param_sfo_bytes(version='01.09'))
        report = self.prepare()
        self.assertEqual(report['source_sha256'], hashlib.sha256(self.eboot).hexdigest())
        self.assertEqual(report['source_path'], str(self.update / 'eboot.bin'))
        self.assertEqual(report['update'], str(self.update))
        self.assertEqual(report['sfo']['APP_VER'], '01.09')
        self.assertEqual(report['resources'], {'chr': 1})

    def test_preparation_falls_back_to_the_game_for_files_the_update_lacks(self):
        self.update.mkdir()
        (self.update / 'eboot.bin').write_bytes(game_elf())
        report = self.prepare()
        self.assertEqual(report['sfo']['APP_VER'], '01.00')
        self.assertEqual(report['bundled_modules'], ['libc.prx'])

    def test_replacing_the_update_eboot_is_prepared_again(self):
        self.update.mkdir()
        first = game_elf(b'\xc3' * 16)
        (self.update / 'eboot.bin').write_bytes(first)
        report = self.prepare()
        second = game_elf(b'\x90' * 16)
        (self.update / 'eboot.bin').write_bytes(second)
        report_again = self.prepare()
        self.assertEqual(report['source_sha256'], hashlib.sha256(first).hexdigest())
        self.assertEqual(report_again['source_sha256'], hashlib.sha256(second).hexdigest())
        self.assertNotEqual(report['source_sha256'], report_again['source_sha256'])
        data = (self.out / 'boot.bin').read_bytes()
        self.assertEqual(data[56 + 1 * 24:][:16], b'\x90' * 16)


if __name__ == '__main__':
    unittest.main()
