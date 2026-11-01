"""Tests for the search recorder."""

import numpy as np
import pytest
from topsearch.utils.recorder import SearchRecorder, note


def test_note_records_stage_and_event():
    recorder = SearchRecorder()
    recorder.note('basin_hopping', 'kept')
    assert len(recorder.events) == 1
    assert recorder.events[0]['stage'] == 'basin_hopping'
    assert recorder.events[0]['event'] == 'kept'


def test_note_records_extra_fields():
    recorder = SearchRecorder()
    recorder.note('neb', 'band_rejected', separation=0.51, reason='too close')
    assert recorder.events[0]['separation'] == pytest.approx(0.51)
    assert recorder.events[0]['reason'] == 'too close'


def test_structures_are_copied_not_referenced():
    """ A search reuses its position array, so storing a reference would make
        every record show the last geometry the search happened to hold. """
    recorder = SearchRecorder()
    position = np.array([1.0, 2.0, 3.0])
    recorder.note('basin_hopping', 'kept', structures=[position])
    position[0] = 99.0
    assert recorder.events[0]['structures'][0][0] == pytest.approx(1.0)


def test_keep_structures_false_omits_geometries():
    recorder = SearchRecorder(keep_structures=False)
    recorder.note('basin_hopping', 'kept', structures=[np.zeros(3)], step=4)
    assert 'structures' not in recorder.events[0]
    assert recorder.events[0]['step'] == 4


def test_of_stage_selects_one_stage():
    recorder = SearchRecorder()
    recorder.note('basin_hopping', 'kept')
    recorder.note('neb', 'band_accepted')
    recorder.note('basin_hopping', 'clashed')
    assert len(recorder.of_stage('basin_hopping')) == 2
    assert len(recorder.of_stage('neb')) == 1
    assert recorder.of_stage('nothing_recorded_this') == []


def test_counts_tallies_stage_and_event_pairs():
    recorder = SearchRecorder()
    recorder.note('basin_hopping', 'kept')
    recorder.note('basin_hopping', 'kept')
    recorder.note('basin_hopping', 'clashed')
    assert recorder.counts() == {('basin_hopping', 'kept'): 2,
                                 ('basin_hopping', 'clashed'): 1}


def test_module_note_is_a_noop_without_a_recorder():
    """ Recording is off by default, so every call site passes None. """
    note(None, 'basin_hopping', 'kept', structures=[np.zeros(3)], step=1)


def test_module_note_forwards_to_the_recorder():
    recorder = SearchRecorder()
    note(recorder, 'connection', 'found', pair=[0, 1], n_found=2)
    assert recorder.counts() == {('connection', 'found'): 1}
    assert recorder.events[0]['pair'] == [0, 1]
