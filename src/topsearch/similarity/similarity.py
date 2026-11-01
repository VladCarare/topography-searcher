""" Similarity module contains classes that evaluate the similarity
    of two different points in a space. The class StandardSimilarity
    is the base class from which atomic and molecular equivalents
    build """

from __future__ import annotations
from typing import TYPE_CHECKING

from copy import deepcopy
import logging
import numpy as np
from numpy.typing import NDArray
from topsearch.data.coordinates import StandardCoordinates

if TYPE_CHECKING:
    from topsearch.data.kinetic_transition_network import KineticTransitionNetwork


class StandardSimilarity:

    """
    Description
    ------------

    Base class for assessing the similarity between two configurations.
    The base class deals with non-atomic systems, which are considerably
    simpler than atomic systems due to the absence of permutation and rotation.
    The distance can simply be the L2 norm between vectors.

    Attributes
    -----------

    distance_criterion : float
        The distance under which two minima are considered the same, for
        proportional_distance set to True this is not an absolute value,
        but the proportion of the total function range
    energy_criterion : float
        The value that the difference in function values must be below
        to be considered the same
    proportional_distance : logical
        Set if the distance_criterion is an absolute value or a proportion
        of the function bounds range
    """

    def __init__(self,
                 distance_criterion: float,
                 energy_criterion: float,
                 proportional_distance: bool = False):
        self.distance_criterion = distance_criterion
        self.energy_criterion = energy_criterion
        self.proportional_distance = proportional_distance
        self.logger = logging.getLogger('similarity')

    def distance(self, coords1: NDArray, coords2: NDArray) -> float:
        """ Returns Euclidean distance between two configurations """
        return np.linalg.norm(coords1 - coords2)

    def centre(self, coords1: StandardCoordinates) -> NDArray:
        """ Returns coords again, included for ease with other classes """
        return coords1.position

    def closest_distance(self, coords1: StandardCoordinates, coords2: NDArray) -> float:
        """ Returns the closest distance between coords1 and coords2.
            Just the Euclidean distance for non-atomic systems """
        return self.distance(coords1.position, coords2)

    def optimal_alignment(self, coords1: StandardCoordinates,
                          coords2: NDArray) -> tuple[float, NDArray, NDArray]:
        """
        Placeholder method to allow the same routines to be used
        in atomic classes, does nothing in this case
        """
        dist = self.closest_distance(coords1, coords2)
        return dist, coords1.position, coords2, None

    def test_same(self, coords1: StandardCoordinates, coords2: NDArray,
                  energy1: float, energy2: float) -> bool:
        """ Returns logical that specifies if two points are the same """
        # Compute the energy difference
        energy_difference = np.abs(energy1 - energy2)
        # For proportional distance we scale by each bound range
        if self.proportional_distance:
            # Find the allowed differences given the bounds
            allowed_differences = (coords1.upper_bounds -
                                   coords1.lower_bounds) * \
                                    self.distance_criterion
            # Check if within specified ellipsoid
            sum_distances = np.sum(np.divide(np.subtract(
                coords1.position, coords2), allowed_differences)**2)
            # If within ellipsoid and energy range then accept
            same = bool((sum_distances <= 1.0) and
                        (energy_difference < self.energy_criterion))
            #if same:
                #self.logger.debug("Minimum too close to existing, energy difference: %e, sum distnaces=%e", energy_difference, sum_distances)

            return same
        
        distance = self.distance(coords1.position, coords2)
        return bool((distance < self.distance_criterion) and
                    (energy_difference < self.energy_criterion))

    def bonding_framework(self, coords: StandardCoordinates,
                          position: NDArray) -> object:
        """ Return a value identifying the bonding framework at position, or
            None to compare every pair directly. Structures whose frameworks
            differ cannot be the same stationary point, so this is a cheap
            pre-filter before the full alignment in test_same. The base class
            makes no assumption that the system is a molecule; see
            MolecularSimilarity for the chemical version. """
        return None

    def is_new_minimum(self, ktn: KineticTransitionNetwork, min_coords: StandardCoordinates,
                       min_energy: float) -> tuple[bool, NDArray]:
        """ Compare to all existing minima and add if different to all
        minima currently in network return True """

        ref_framework = self.bonding_framework(min_coords,
                                               min_coords.position)

        # Loop over all other minima and if same as any then do not add
        for i in range(ktn.n_minima):
            if ref_framework is not None and \
                    self.bonding_framework(
                        min_coords,
                        ktn.get_minimum_coords(i)) != ref_framework:
                continue

            if self.test_same(min_coords,
                              ktn.get_minimum_coords(i),
                              min_energy,
                              ktn.get_minimum_energy(i)):
                return False, i
        return True, None

    def is_new_ts(self, ktn: KineticTransitionNetwork, ts_coords: StandardCoordinates,
                  ts_energy: float) -> tuple[bool, NDArray]:
        """ Compare transition state to all other currently in the network G
            and return False if same as any of them """

        ref_framework = self.bonding_framework(ts_coords, ts_coords.position)

        # Loop over all transition states, including cases of multiple TS per pair of nodes
        for node1, node2, edge_index in ktn.G.edges:

            if ref_framework is not None and \
                    self.bonding_framework(
                        ts_coords,
                        ktn.get_ts_coords(node1, node2,
                                          edge_index)) != ref_framework:
                continue

            # Check if each transition state is a match
            if self.test_same(ts_coords,
                              ktn.get_ts_coords(node1, node2, edge_index),
                              ts_energy,
                              ktn.get_ts_energy(node1, node2, edge_index)):
                self.logger.debug("Repeated transition state connecting "
                                  f"{node1} and {node2}\n")
                return False, node1, node2
        return True, None, None

    def usable(self, positions: list, energies: list) -> bool:
        """ Whether a stationary point can safely be added to the network.

            A non-finite energy or coordinate loses every comparison it takes
            part in rather than raising, so no later test rejects it, and once
            in the network it corrupts the energy ordering, the barrier
            heights and the global minimum for every other structure, not
            only for itself. Every caller adds through this module, so one
            check here covers basin hopping and the connection stage alike.
        """
        for position in positions:
            if not np.all(np.isfinite(position)):
                self.logger.warning("Discarding a stationary point with "
                                    "non-finite coordinates")
                return False
        for energy in energies:
            if not np.isfinite(energy):
                self.logger.warning("Discarding a stationary point with "
                                    f"non-finite energy {energy}")
                return False
        return True

    def test_new_minimum(self, ktn: KineticTransitionNetwork, min_coords: StandardCoordinates,
                         min_energy: float) -> None:
        """ Evaluate if a minimum is different to all current minima,
            check the minimum passes the required tests, and if both are
            True then add to network """

        if not self.usable([min_coords.position], [min_energy]):
            return
        if not self.is_new_minimum(ktn, min_coords, min_energy)[0]:
            return
        ktn.add_minimum(min_coords.position, min_energy)
        self.logger.debug(f"New minimum with energy {min_energy}")

    def test_new_ts(self, ktn: KineticTransitionNetwork,
                    ts_coords: StandardCoordinates, ts_energy: float,
                    min_plus_coords: NDArray, e_plus: float,
                    min_minus_coords: NDArray, e_minus: float) -> None:
        """ Evaluate if the transition state is not a repeat, and that
            all stationary points are valid. If they are then add
            transition state to network with indices of connected minima """

        if not self.usable([ts_coords.position, min_plus_coords,
                            min_minus_coords],
                           [ts_energy, e_plus, e_minus]):
            return
        # Check if the transition state is new or repeated
        if not self.is_new_ts(ktn, ts_coords, ts_energy)[0]:
            self.logger.debug("Repeated transition state\n")
            return

        # Set up classes for the minima to compare
        min_plus = deepcopy(ts_coords)
        min_minus = deepcopy(ts_coords)
        min_plus.position = min_plus_coords
        min_minus.position = min_minus_coords
        # New transition state and all valid stationary points
        # Find the indices of the connected minima
        try:
            index_plus = self.is_new_minimum(ktn, min_plus, e_plus)[1]
        except ValueError:
            index_plus = None

        try:
            index_minus = self.is_new_minimum(ktn, min_minus, e_minus)[1]
        except ValueError:
            index_minus = None

        if index_plus is None:
            ktn.add_minimum(min_plus.position, e_plus)
            index_plus = ktn.n_minima-1
        if index_minus is None:
            ktn.add_minimum(min_minus.position, e_minus)
            index_minus = ktn.n_minima-1

        # Add the transition state to the network
        self.logger.debug(f"New transition state connecting minima"
                        f" {index_plus} and {index_minus}\n")

        ktn.add_ts(ts_coords.position, ts_energy, index_plus, index_minus)


from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

def create_mol_from_coordinates(elements, coordinates):
    """
    Create an RDKit molecule from elements and coordinates.
    
    Parameters
    ----------
    elements : list
        List of element symbols
    coordinates : numpy.ndarray
        Array of 3D coordinates
        
    Returns
    -------
    rdkit.Chem.rdchem.Mol
        RDKit molecule object
    """
    mol = Chem.RWMol()
    
    # Add atoms to the molecule
    for element in elements:
        atom = Chem.Atom(element)
        mol.AddAtom(atom)
    
    # Add a conformer and set 3D coordinates
    conf = Chem.Conformer(len(elements))
    for i, coord in enumerate(coordinates):
        conf.SetAtomPosition(i, coord)
    mol.AddConformer(conf)
    
    return mol
