""" The recorder module collects every decision a search makes, together with
    the structures behind it, so a run can be explained after the fact """

import numpy as np
from numpy.typing import NDArray


class SearchRecorder:

    """
    Description
    ------------

    Collects the decisions taken during a search. A search throws most of its
    work away -- perturbations that clashed, bands that could not be used,
    transition state searches that did not converge -- and keeps only what
    survived, which makes a disappointing result impossible to explain. Pass
    one of these to the search components and every decision is kept, with the
    geometry it was taken about.

    Holds positions rather than ase objects, and writes nothing itself: the
    caller decides what the structures are called and where they go.

    Attributes
    ----------
    events : list
        One dictionary per decision, in the order they were taken. Each has at
        least 'stage' and 'event', plus whatever the caller recorded.
    keep_structures : bool
        Whether to store geometries as well as the decisions. Turn off to keep
        a long run's memory use down when only the counts are wanted.
    """

    def __init__(self, keep_structures: bool = True) -> None:
        self.events = []
        self.keep_structures = keep_structures

    def note(self, stage: str, event: str,
             structures: list[NDArray] = None, **fields) -> None:
        """ Record one decision. `structures` is a list of flat position
            arrays the decision was about, copied so later moves do not
            rewrite history. """
        entry = {'stage': stage, 'event': event}
        entry.update(fields)
        if structures is not None and self.keep_structures:
            entry['structures'] = [np.array(s, dtype=float).copy()
                                   for s in structures]
        self.events.append(entry)

    def of_stage(self, stage: str) -> list[dict]:
        """ Every event one stage recorded. """
        return [e for e in self.events if e['stage'] == stage]

    def counts(self) -> dict:
        """ How many of each (stage, event), for a quick summary of a run. """
        tally = {}
        for entry in self.events:
            key = (entry['stage'], entry['event'])
            tally[key] = tally.get(key, 0) + 1
        return tally


def note(recorder: SearchRecorder, stage: str, event: str,
         structures: list[NDArray] = None, **fields) -> None:
    """ Record a decision if anyone is recording.

        A free function rather than a method so the call sites stay a single
        line whether or not a recorder was supplied, without every class
        needing its own guard or a mixin to inherit one.
    """
    if recorder is None:
        return
    recorder.note(stage, event, structures=structures, **fields)
