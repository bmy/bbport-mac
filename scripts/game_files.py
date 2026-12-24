#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""The game's files, with the update folder's copies taking the place of the base game's.

The same rule as the runtime (src/runtime_file.c): BB_UPDATE_DIR names the update folder;
otherwise a folder beside BB_GAME_DIR (the game the user chose) or the game folder passed here:
<game>-UPDATE, <game>-update, <game>-patch, <game>-PATCH, <game>-Patch. Preparation reads
eboot.bin, sce_module/* and sce_sys through this module, so a game folder without eboot.bin
works when the update ships one. Written as a script, it answers the launcher and run.sh:
game_files.py --update-dir GAME, game_files.py --find GAME RELATIVE_PATH.
"""
import argparse
import os
from pathlib import Path
import sys

SUFFIXES = ('-UPDATE', '-update', '-patch', '-PATCH', '-Patch')
# GameFiles(update=AUTO): find the folder (BB_UPDATE_DIR, else beside the game); update=None: none.
AUTO = object()


def update_dir(game, env=None):
    """The update folder, or None. An explicit BB_UPDATE_DIR wins; a set but missing one means
    no update (as the runtime: it does not fall back to a folder found beside the game)."""
    env = os.environ if env is None else env
    explicit = env.get('BB_UPDATE_DIR')
    if explicit:
        path = Path(explicit)
        return path if path.is_dir() else None
    root = Path(env.get('BB_GAME_DIR') or game)
    for suffix in SUFFIXES:
        candidate = Path(f'{root}{suffix}')
        if candidate.is_dir():
            return candidate
    return None


class GameFiles:
    """Files of the base game and of its update folder, update first for every file."""

    def __init__(self, game, update=AUTO, env=None):
        self.game = Path(game)
        if update is AUTO:
            self.update = update_dir(self.game, env)
        else:
            self.update = Path(update) if update is not None else None

    def path(self, relative):
        """The update's copy of `relative` when it exists, else the game's path (which may not)."""
        if self.update is not None:
            candidate = self.update / relative
            if candidate.exists():
                return candidate
        return self.game / relative

    def is_file(self, relative):
        return self.path(relative).is_file()

    def read_bytes(self, relative):
        return self.path(relative).read_bytes()

    def list_dir(self, relative):
        """Names in a folder, update and game united (a case-insensitive update copy wins)."""
        names = {}
        for root in (self.game, self.update):
            if root is None:
                continue
            folder = root / relative
            if not folder.is_dir():
                continue
            for entry in folder.iterdir():
                names[entry.name.casefold()] = entry.name
        return [names[key] for key in sorted(names)]

    def walk(self, folder=''):
        """(path relative to the game, host path) of every file under `folder` (a game path),
        the update's copies replacing the game's; sorted by the relative path."""
        found = {}
        prefix = Path(folder)
        for root in (self.game, self.update):
            if root is None:
                continue
            base = root / prefix
            if not base.is_dir():
                continue
            for directory, _dirs, names in os.walk(base, followlinks=True):
                directory = Path(directory)
                for name in names:
                    path = directory / name
                    relative = prefix / path.relative_to(base)
                    found[relative.as_posix().casefold()] = (relative, path)
        return [found[key] for key in sorted(found)]


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update-dir', type=Path, metavar='GAME')
    parser.add_argument('--find', nargs=2, metavar=('GAME', 'PATH'))
    args = parser.parse_args(argv[1:])
    if args.update_dir is not None:
        found = update_dir(args.update_dir)
        if found is not None:
            print(found)
        return 0 if found is not None else 1
    if args.find is not None:
        found = GameFiles(args.find[0]).path(args.find[1])
        if found.is_file():
            print(found)
            return 0
        return 1
    parser.print_usage(sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
