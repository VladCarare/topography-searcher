""" This module contains the algorithms for deciding on sampling
    of the function space to map the topography, and running different
    exploration algorithms """

import logging
import os
from timeit import default_timer as timer
import multiprocessing
from copy import deepcopy
import warnings

import numpy as np
from numpy.typing import NDArray

from topsearch.utils.parallel import run_parallel
from topsearch.data.coordinates import StandardCoordinates

from topsearch.data.kinetic_transition_network import KineticTransitionNetwork
from topsearch.global_optimisation.basin_hopping import BasinHopping
from topsearch.potentials.potential import Potential
from topsearch.similarity.similarity import StandardSimilarity
from topsearch.utils.recorder import SearchRecorder, note
from topsearch.transition_states.hybrid_eigenvector_following import HybridEigenvectorFollowing
from topsearch.transition_states.nudged_elastic_band import NudgedElasticBand
from ..analysis.pair_selection import connect_unconnected, \
    closest_enumeration, dihedral_enumeration, read_pairs
from ..analysis.minima_properties import get_invalid_minima, \
    get_bounds_minima, get_all_bounds_minima
from ..minimisation import lbfgs
from tqdm.auto import tqdm
from multiprocessing import current_process
from concurrent.futures import ProcessPoolExecutor, as_completed


class NetworkSampling:

    """
    Description
    -----------

    A class that can sample configuration space given a network of minima
    and transition states. Connections are attempted between minima to find
    intervening transition states. Sampling can be applied repeatedly to
    connect all minima by a series of transition states.

    Attributes
    -----------

    ktn : class instance
        Contains the network of all known minima and transition states, along
        with their properties and operations on the network. Decide where to
        sample next from network properties and add new stationary points
    coords : class instance
        The type of coordinates that are being used when exploring space
    global_optimiser : class instance
        Global optimisation algorithm that locates low-valued minima of the
        given potential
    single_ended_search : class instance
        Single ended transition state search algorithms to locate transition
        states from a single given point
    double_ended_search : class instance
        Double ended transition state search algorithms to produce minimum
        energy paths between two minima that locate approximate transition
        states
    similarity : class instance
        The object that evaluates the similarity of two points in space
    multiprocessing_on : bool
        Specifies if exploration should be run in parallel
    n_processes : int
        The number of cores used if multiprocessing_on is True
    """

    def __init__(self,
                 ktn: KineticTransitionNetwork,
                 coords: StandardCoordinates,
                 global_optimiser: BasinHopping,
                 single_ended_search: HybridEigenvectorFollowing,
                 double_ended_search: NudgedElasticBand,
                 similarity: StandardSimilarity,
                 multiprocessing_on: bool = False,
                 n_processes: int = 0,
                 output_level: int = 0,
                 log_dir: str = os.getcwd(),
                 max_connection_attempts_per_pair = 3,
                 recorder: SearchRecorder | None = None) -> None:
        self.ktn = ktn
        self.coords = coords
        self.global_optimiser = global_optimiser
        self.single_ended_search = single_ended_search
        self.double_ended_search = double_ended_search
        self.similarity = similarity
        self.multiprocessing_on = multiprocessing_on
        self.n_processes = n_processes
        self.logger = logging.getLogger('network_sampling')
        self.log_dir = log_dir
        self.max_connection_attempts_per_pair = max_connection_attempts_per_pair
        self.recorder = recorder
                                        
        self.output_level = output_level

    # OVERALL LANDSCAPE EXPLORATION

    def get_minima(self, coords: StandardCoordinates, n_steps: int, conv_crit: float,
                   temperature: float, test_valid: bool = True, initial_positions = None, num_proc=1) -> None:
        """ Perform global optimisation to locate low-valued minima """
        if initial_positions is not None:
            delta = set(map(tuple, self.ktn.get_attempted_positions()))
            remaining_positions = np.array([x for x in initial_positions if tuple(x) not in delta])
            self.logger.info(f"Skipping {len(initial_positions) - len(remaining_positions)} as they've already been attempted")
            self.global_optimiser.run_batch(initial_positions=remaining_positions, coords=coords, n_steps=n_steps,
                                  conv_crit=conv_crit, temperature=temperature, num_proc=self.n_processes)   
        else:
            self.global_optimiser.run(coords=coords, n_steps=n_steps,
                                  conv_crit=conv_crit, temperature=temperature)
        # After finishing basin-hopping remove any minima that are not allowed
        if test_valid:
            invalid_min = get_invalid_minima(self.ktn,
                                             self.global_optimiser.potential,
                                             coords)
            self.ktn.remove_minima(invalid_min)

    def get_transition_states(self, method: str, neighbours: int = 2,
                              remove_bounds_minima: bool = False,
                              all_bounds: bool = False,
                              cycles: int = None) -> None:
        """ Default algorithm for generating a landscape from a set of minima.
            Combines different sampling methods in sequence to find transition
            states between minima and produce a fully connected network.
            Updates the ktn.G network with any new transition states

            Parameters
            ----------
            method : str
                Pair selection scheme, see select_minima
            neighbours : int
                How many nearest neighbours each minimum is paired with. Pair
                selection runs once, not in a loop, so this is the whole
                extent of the search: once neighbours reaches n_minima - 1
                every pair has been enumerated and raising it further changes
                nothing at all, runtime included. A value well below the
                number of minima leaves most pairs never attempted.
            cycles : int
                Deprecated former name for neighbours. It suggested repeated
                rounds, which is not what the argument does.
        """

        if cycles is not None:
            warnings.warn(
                "get_transition_states(cycles=...) is deprecated: the "
                "argument sets how many nearest neighbours each minimum is "
                "paired with, not a number of rounds. Use neighbours=...",
                DeprecationWarning, stacklevel=2)
            neighbours = cycles

        # Remove any edge cases that are high in energy and not connected
        if remove_bounds_minima:
            if all_bounds:
                bounds_minima = get_all_bounds_minima(self.ktn, self.coords)
            else:
                bounds_minima = get_bounds_minima(self.ktn, self.coords)
            self.ktn.remove_minima(bounds_minima)
        # Run a set of initial connections for all minima
        pairs = self.select_minima(self.coords, method, neighbours)
        self.run_connection_attempts(pairs)
        # Remove any additional bounds minima found during sampling
        if remove_bounds_minima:
            if all_bounds:
                bounds_minima = get_all_bounds_minima(self.ktn, self.coords)
            else:
                bounds_minima = get_bounds_minima(self.ktn, self.coords)
            self.ktn.remove_minima(bounds_minima)

    # CONNECTING MINIMA FUNCTIONS

    def run_connection_attempts(self, total_pairs: list) -> None:
        """
        Given the pairs of minima that have been selected for connection,
        run the connection attempts in parallel or serial and add any
        new transition states to the network
        """
        self.logger.info(f"Running connection attempts for {len(total_pairs)} pairs")

        # Set off connection attempts from the list total_pairs. A bound
        # method rather than a closure, since the parallel path pickles it.
        if self.multiprocessing_on:
            results = run_parallel(self.attempt_connection, total_pairs,
                                   processes=self.n_processes,
                                   return_input=True)
        else:
            results = ((pair, self.attempt_connection(pair))
                       for pair in total_pairs)

        # Counted here rather than inside the attempt, because the parallel
        # path runs the attempt in a child process, where anything recorded
        # on self is thrown away when the process exits.
        failed_pairs = []

        for pair, stationary_point_information in results:
            self.logger.debug(f"Got a result for pair {pair}")
            if stationary_point_information is None:
                failed_pairs.append(list(pair))
            self.ktn.pairlist = np.append(
                    self.ktn.pairlist, np.array([np.sort(pair)]), axis=0)
            self.ktn.dump_network()

            if stationary_point_information is not None:
                for j in stationary_point_information:
                    self.logger.debug(f"Got stationary_point_information: {j}")
                    self.coords.position = j[0]
                    self.similarity.test_new_ts(self.ktn,
                                                self.coords, j[1],
                                                j[2], j[3],
                                                j[4], j[5])
        if failed_pairs:
            self.logger.warning(
                f"{len(failed_pairs)} of {len(total_pairs)} connection "
                f"attempts failed and were skipped: {failed_pairs}")


    def attempt_connection(self, pair: list) -> list:
        """ Run one connection attempt, returning None if it fails.

            Interpolating between two minima can stretch a bond far enough
            that the dihedrals being rotated no longer refer to a bond that
            exists, which raises from deep inside the band construction.
            Losing one connection is a far smaller cost than losing every
            result the run has already accumulated.

            None is reserved for a failure. A successful attempt that finds
            nothing returns an empty list, so the caller can tell them apart.
        """
        try:
            found = self.connection_attempt(pair)
        except Exception as error:
            self.logger.warning(f"Connection attempt failed for pair {pair}, "
                                f"skipping it", exc_info=True)
            note(self.recorder, 'connection', 'raised', pair=list(pair),
                 error=f"{type(error).__name__}: {error}")
            return None
        note(self.recorder, 'connection',
             'refused' if found is None else
             ('found_nothing' if len(found) == 0 else 'found'),
             pair=list(pair),
             n_found=None if found is None else len(found))
        return found

    def connection_attempt(self, pair: list) -> list:
        """ Perform a connection attempt between a pair of selected minima 
            that are specified nodes of the network graph with the aim of
            finding transition states between them. Returns a list of all
            transition states and their connected minima
            with each transition state as a sublist """

        connection_start_time = timer()
        local_coords = deepcopy(self.coords)
        # Get the coordinates, check them and align them
        min1, min2, repeats, permutation = \
            self.prepare_connection_attempt(local_coords, pair)
        local_coords.position = min1
        if min1 is None:
            return []

        # Do a double ended transition state search
        neb_start_time = timer()
        candidates, positions = \
            self.double_ended_search.run(local_coords, min2, repeats,
                                         permutation)
        neb_end_time = timer()

        self.logger.info(f"{np.size(candidates)} candidates from NEB after "
                    f"Force constant: "
                    f"{self.double_ended_search.force_constant}\n")

        # Try and converge each candidate to a true transition state
        hef_start_time = timer()
        stationary_point_information = []
        for ts_search_number, ts_candidate in enumerate(positions, start=1):
            local_coords.position = ts_candidate
            ts_coords, e_ts, min_plus, e_plus, min_minus, e_minus, neg_eig = \
                self.single_ended_search.run(local_coords, tag=f"{pair[0]}-{pair[1]}")
            # Check search was successful
            if ts_coords is not None:
                self.logger.debug(f"{ts_search_number}: Converged")
                stationary_point_information.append(
                        [ts_coords, e_ts, min_plus, e_plus, min_minus,
                         e_minus, neg_eig])
            else:
                self.write_failure_condition()

        #  Work out the timings for each part of the connection
        end_time = timer()
        self.write_connection_output(end_time-connection_start_time,
                                     neb_end_time - neb_start_time,
                                     end_time - hef_start_time)
        
        self.logger.debug(f"stationary_point_information: {stationary_point_information}")
        return stationary_point_information

    def write_connection_output(self, connection_length: float,
                                neb_length: float, hef_length: float) -> None:
        """ Write the timings for the connection attempt """

        self.logger.info(f"Completed connection attempt in "
                        f"{connection_length} s:"
                        f"NEB ({neb_length}), HEF ({hef_length})\n")
        self.logger.info('-------------------------\n')

    def prepare_connection_attempt(self, coords: StandardCoordinates, pair: list) -> NDArray:
        """ Prepare the two minima for connection in a double ended
            transition state search. Find the coordinates of each
            minimum. Check that the pair is valid and how many times
            it has been repeated. Align the two conformations. """

        node1 = pair[0]
        node2 = pair[1]
        self.logger.info(f"Connection attempt between minima pair: "
                        f"{node1} {node2}\n\n")
        # Check if we should connect this pair
        allowed, repeats = self.check_pair(node1, node2)
        if not allowed:
            return None, None, None, None
        # Calculate the positions of nodes in network
        min1 = self.ktn.get_minimum_coords(node1)
        coords.position = min1
        min2 = self.ktn.get_minimum_coords(node2)
        # Align the second coordinates to the first to make
        # double ended search more efficient
        dist, min1, min2, permutation = \
            self.similarity.optimal_alignment(coords, min2)
        return min1, min2, repeats, permutation

    def check_pair(self, node1: int, node2: int) -> tuple[bool, int]:
        """ Determines if a connection between this pair should be tried
            again. Attempts are limited by max_connection_attempts_per_pair.
            A pair that already has a transition state is still eligible,
            since two minima can be joined by several distinct transition
            states, which the network stores as parallel edges.

            Measured effect, salicylic acid with AIMNet2, matched on
            starting structure and seed, against refusing such a pair:

                cycles=2, 15 runs    89 -> 90 transition states  (+1%)
                cycles=4, 18 runs   143 -> 148                   (+3%)

            Minima were identical in both comparisons and runtimes agreed
            within a few percent. Parallel edges are mostly reachable
            either way, because one connection attempt converges several
            NEB candidates and tests each, so this is a small gain rather
            than the removal of a hard limit. Return logical that
            determines if pair should be attempted """

        # Calculate the number of times this pair has been tried
        repeats = 0
        for i in self.ktn.pairlist:
            if np.array_equal(i, np.sort([node1, node2])):
                repeats += 1
        # Report if retrying a connection

        if repeats > 0 and repeats < self.max_connection_attempts_per_pair:
            self.logger.info("Connection already attempted. Trying again\n")
        #  Only try three times before giving up
        elif repeats >= self.max_connection_attempts_per_pair:
            self.logger.info("Connection attempted too many times.")
            return False, repeats
        # Avoid connections between minimum and itself
        if node1 == node2:
            return False, repeats
        return True, repeats

    def write_failure_condition(self) -> None:
        """ Writes reason for transition state location failure to file """
        # Built here rather than inline because note() cannot no-op an
        # argument that has already been evaluated, and coords is optional:
        # without this the default, non-recording path dereferences None.
        structures = None
        if self.recorder is not None and self.coords is not None:
            structures = [self.coords.position]
        note(self.recorder, 'transition_state', 'not_converged',
             structures=structures,
             reason=str(self.single_ended_search.failure))
        self.logger.info("TS search did not converge. ")
        if self.single_ended_search.failure == 'SDpaths':
            self.logger.info("Steepest descent paths did not converge\n")
        elif self.single_ended_search.failure == 'eigenvector':
            self.logger.info("Eigenvector is zero\n")
        elif self.single_ended_search.failure == 'eigenvalue':
            self.logger.info("Eigenvalue is zero\n")
        elif self.single_ended_search.failure == 'bounds':
            self.logger.info("Transition state outside bounds\n")
        elif self.single_ended_search.failure == 'steps':
            self.logger.info("Too many steps\n")
        elif self.single_ended_search.failure == 'pushoff':
            self.logger.info("Can't find a pushoff\n")
        elif self.single_ended_search.failure == 'invalid_ts':
            self.logger.info("Invalid transition state\n")

    def select_minima(self, coords: StandardCoordinates, option: str,
                      neighbours: int) -> list:
        """
        Make decisions about which pairs of minima we should be connecting.
        Pick one of three schemes designed to connect minima:
        'DihedralEnumeration' - for each minimum generate pairs with the
        minima fewest dihedral rotations away, so that each interpolation
        turns as few angles at once as it can while leaving every minimum
        reachable. Not the default: compared against ClosestEnumeration
        over 100 landscapes it recovered no more of the DFT reference and
        did not reduce off-bonding structures, so there is no reason to
        prefer it yet.
        'ClosestEnumeration' - for each minimum generate pairs with the minima
                               that are closest in Euclidean distance.
        'ConnectUnconnected' - select pairs of minima that are closest in
                               Euclidean distance with the constraint that
                               one minimum must be connected to the
                               global minimum, and one must not.
        'ReadPairs' - take the list of connections from the file 'pairs.txt'
        """

        #  Write which method we are using to logfile
        self.logger.debug("------- SAMPLING THE NETWORK ---------\n")
        self.logger.debug(f"Exploring the landscape for {self.ktn.n_minima}"
                        f" after removing minima at bounds\n")
        if option == "ClosestEnumeration":
            self.logger.debug("Scheme: ClosestEnumeration\n")
        elif option == "DihedralEnumeration":
            self.logger.debug("Scheme: DihedralEnumeration\n")
        elif option == "ConnectUnconnected":
            self.logger.debug("Scheme: ConnectUnconnected\n")
        elif option == "ReadPairs":
             self.logger.debug("Scheme: ReadPairs\n")
        self.logger.debug("-----------------\n")
        #  Run the pair selection method
        if option == "DihedralEnumeration":
            pairs = dihedral_enumeration(self.ktn, coords, neighbours)
        elif option == "ClosestEnumeration":
            pairs = closest_enumeration(self.ktn, self.similarity,
                                        coords, neighbours)
        elif option == "ConnectUnconnected":
            pairs = connect_unconnected(self.ktn, self.similarity,
                                        coords, neighbours)
        elif option == "ReadPairs":
            pairs = read_pairs()
        return pairs


    def reconverge_minima(self, potential: Potential, reconv_crit: float) -> None:
        """ Reconverge the minima we have found in ktn, allows for higher
            accuracy after running basin-hopping """

        start_time = timer()
        # Get the coordinates of all minima to reconverge
        coordinates = []
        for i in range(self.ktn.n_minima):
            coordinates.append(self.ktn.get_minimum_coords(i))
        # Reoptimise all the minima and accumulate in list
        minima_information = []
        for minimum in coordinates:
            reconv_coords, reconv_energy, results_dict = \
                lbfgs.minimise(func_grad=potential.function_gradient,
                               initial_position=minimum,
                               bounds=self.coords.bounds,
                               conv_crit=reconv_crit)
            minima_information.append([reconv_coords, reconv_energy])
        # Empty the current network
        self.ktn.reset_network()
        # Get the unique minima from the reconverged
        for i in range(len(minima_information)):
            self.coords.position = minima_information[i][0]
            energy = minima_information[i][1]
            self.similarity.test_new_minimum(self.ktn, self.coords, energy)
        end_time = timer()
        self.logger.debug(f"{self.ktn.n_minima} distinct minima after "
                        f"reconvergence\nReconvergence completed in "
                        f"{end_time - start_time}\n\n")

    def reconverge_landscape(self, potential: Potential,
                             reconv_crit: float) -> None:
        """ Reconverge all stationary points in a landscape. Useful
            for finding the corresponding points in a different potential """

        start_time = timer()
        # Get the coordinates of all stationary points to reconverge
        min_coordinates = []
        ts_coordinates = []
        for i in range(self.ktn.n_minima):
            min_coordinates.append(self.ktn.get_minimum_coords(i))
        for u, v, edge_index in self.ktn.G.edges:
            ts_coordinates.append(self.ktn.get_ts_coords(u, v, edge_index))
        # Reoptimise all the minima
        minima_information = []
        for minimum in min_coordinates:
            reconv_coords, reconv_energy, results_dict = \
                lbfgs.minimise(func_grad=potential.function_gradient,
                               initial_position=minimum,
                               bounds=self.coords.bounds,
                               conv_crit=reconv_crit)
            minima_information.append([reconv_coords, reconv_energy])
        # Then the transition states
        ts_information = []
        for ts in ts_coordinates:
            self.coords.position = ts
            ts_information.append(self.single_ended_search.run(self.coords))
        # Reset the network
        self.ktn.reset_network()
        # Test for uniqueness and add each to the kinetic transition network
        for i in range(len(minima_information)):
            self.coords.position = minima_information[i][0]
            energy = minima_information[i][1]
            self.similarity.test_new_minimum(self.ktn, self.coords, energy)
        # A single transition state failing to reconverge should not abandon
        # the whole landscape, so count them and carry on
        fail_count = 0
        for ct, i in enumerate(ts_information):
            try:
                self.coords.position = i[0]
                self.similarity.test_new_ts(self.ktn, self.coords, i[1], i[2],
                                            i[3], i[4], i[5])
            except Exception:
                self.logger.warning(
                    f"Failed reconverging transition state {ct}",
                    exc_info=True)
                fail_count += 1
        end_time = timer()

        self.logger.debug(f"{self.ktn.n_minima} distinct minima and "
                          f"{self.ktn.n_ts} transition states after "
                          f"reconvergence\nReconvergence completed in "
                          f"{end_time - start_time}\n"
                          f"failed on {fail_count} transition states\n\n")
