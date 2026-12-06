"""The improvisation note: one file, never a character sheet, never an overwritten guess."""

from __future__ import annotations

import pathlib

import pytest

from bot_core import npc_notes
from bot_core.image_records import ImageRecord


def _record(plan, invented):
    rec = ImageRecord(request='der Bandit am Tor', request_id='r001', source='test')
    rec.plan = plan
    rec.invented = invented
    return rec


PLAN = {'figures': [
    {'name': 'Rat-Folk Bandit', 'look': 'crude iron knife, hunched grey-furred rat-folk',
     'source': ''},
    {'name': 'Seta Onix', 'look': 'a quokka with a bow', 'source': 'Characters/Player Characters.md'},
]}


def test_only_invented_named_figures_with_a_look_are_written():
    looks = npc_notes.looks_from_plan(PLAN, ['Rat-Folk Bandit'])
    assert list(looks) == ['Rat-Folk Bandit']
    assert npc_notes.looks_from_plan(PLAN, []) == {}
    assert npc_notes.looks_from_plan(None, ['Rat-Folk Bandit']) == {}
    # WHO is invented is the composer's call (`FINDING_POLICY`: `look_invented`), and this
    # module writes exactly the names it is handed — a party member the composer never
    # called invented is simply not in that list.
    assert 'Seta Onix' not in npc_notes.looks_from_plan(PLAN, ['someone else'])


def test_the_same_name_is_never_written_twice_and_never_overwritten():
    first, written, skipped = npc_notes.add_looks('', {'Rat-Folk Bandit': 'grey rat with a cleaver'},
                                                 '2026-12-06')
    assert written == ['Rat-Folk Bandit'] and skipped == []
    assert 'grey rat with a cleaver' in first
    # A later request inventing the SAME name differently keeps the painted guess.
    second, written2, skipped2 = npc_notes.add_looks(
        first, {'rat folk bandit': 'a wolf in a fine coat'}, '2026-12-07')
    assert written2 == [] and skipped2 == ['rat folk bandit']
    assert 'grey rat with a cleaver' in second
    assert 'a wolf in a fine coat' not in second
    assert second.count('Rat-Folk Bandit') == 1


def test_a_new_name_is_appended_under_the_existing_ones():
    text = npc_notes.HEADER + '- **Snarl** — a wiry rat-folk … _(improvised 2026-12-01)_' + chr(10)
    out, written, _ = npc_notes.add_looks(text, {'Boss Frey': 'a tall owl-folk in a cloak'}, '2026-12-06')
    assert written == ['Boss Frey']
    assert out.index('Snarl') < out.index('Boss Frey')
    assert out.endswith(chr(10))


def test_the_note_lives_beside_the_party_sheet(tmp_path, monkeypatch):
    sheet_dir = tmp_path / 'vault' / 'Characters'
    sheet_dir.mkdir(parents=True)
    sheet = sheet_dir / 'Player Characters.md'
    sheet.write_text('> species: badger' + chr(10), encoding='utf-8')

    class _Profile:
        def sheet_path(self):
            return sheet

    assert npc_notes.note_path(_Profile()) == sheet_dir / npc_notes.NOTE_NAME
    monkeypatch.setenv('KB_PATH', str(tmp_path / 'vault'))


def test_a_long_look_is_written_but_truncated_to_the_notes_ceiling():
    long_look = ' '.join(f'word{i}' for i in range(200))
    out, written, _ = npc_notes.add_looks('', {'Thin Man': long_look}, '2026-12-06')
    assert written == ['Thin Man']
    line = next(ln for ln in out.splitlines() if 'Thin Man' in ln)
    assert len(line.split()) < npc_notes.MAX_WORDS + 20


def test_the_switch_off_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(npc_notes.settings, 'IMAGE_NPC_WRITEBACK', False)
    monkeypatch.setattr(npc_notes, 'note_path', lambda profile=None: tmp_path / 'note.md')
    rec = _record(PLAN, ['Rat-Folk Bandit'])
    assert npc_notes.persist(rec) is None
    assert not (tmp_path / 'note.md').exists()

    monkeypatch.setattr(npc_notes.settings, 'IMAGE_NPC_WRITEBACK', True)
    done = npc_notes.persist(rec, today='2026-12-06')
    assert done is not None
    path, written, _ = done
    assert path.exists() and written == ['Rat-Folk Bandit']
    assert 'grey-furred rat-folk' in path.read_text(encoding='utf-8')


@pytest.mark.asyncio
async def test_indexing_a_failure_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setattr(npc_notes, 'note_path', lambda profile=None: tmp_path / 'note.md')

    async def _boom(path):
        raise RuntimeError('index down')

    monkeypatch.setattr('kb.retrievers.update_kb_document', _boom)
    rec = _record(PLAN, ['Rat-Folk Bandit'])
    written = await npc_notes.persist_and_index(rec)
    assert written == ['Rat-Folk Bandit']
    assert (tmp_path / 'note.md').exists()
