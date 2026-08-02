"""
The beta search: which hold does each limb go on, and in what order.

A state is simply which hold each of the four limbs is on. A move shifts ONE
limb to a different hold. The search starts with the hands on the start
hold(s) and ends when either hand reaches the finish hold. A* orders the
frontier, preferring fewer moves, shorter reaches and more comfortable body
positions.

A candidate state survives only if:

  * the contacts are not implausibly crossed and the body is the right way up
    (climb.planner.constraints.contacts_plausible),
  * some torso position exists from which all four limbs reach their holds
    (climb.planner.kinematics.place_body), and
  * that position passes the balance and foot-placement rules.

While a limb is in flight the other three still have to hold the climber on,
so the three-contact intermediate is checked too. If the intermediate is
infeasible the move can only be done by jumping: it is kept — and labelled a
dyno downstream — as long as the travel is within a jump's reach, and pruned
otherwise.

WHAT THIS SEARCH DOES NOT DO: physics. It answers "can a body of these
proportions reach these holds in this order", not "can it stay on the wall".
When it finds nothing it says why (PlanResult.reason) and never invents a
sequence.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from climb.core.beta import HANDS, LIMBS, Beta, Limb, Move, Pose
from climb.core.body import BodyModel
from climb.core.geometry import Point
from climb.core.route import Route
from climb.planner.constraints import contacts_plausible, make_plausibility_check
from climb.planner.kinematics import (
    PixelBody,
    Placement,
    build_pose,
    place_body,
    to_pixels,
)
from climb.planner.technique import label_move

# One state: the hold ID under each limb, in LIMBS order
# (left_hand, right_hand, left_foot, right_foot).
State = tuple[str, str, str, str]

# How a state was reached: the state before it, the limb that moved, and
# whether the move had to be dynamic (no feasible three-contact intermediate).
Predecessor = tuple[State, Limb, bool]

# Hop count standing in for "no chain of holds leads to the finish from here".
_UNREACHABLE = 10**9


@dataclass(frozen=True, slots=True)
class SearchOptions:
    """
    Tunables for the beta search.

    Attributes:
        max_states (int): Stop after expanding this many states and say the
            limit was hit, rather than searching forever.
        max_moves (int): Refuse betas longer than this many moves.
        max_start_positions (int): How many candidate starting stances to
            seed the search with, most comfortable first.
        move_cost (float): Base cost of any move — what makes the search
            prefer shorter sequences.
        reach_weight (float): Cost per unit of limb travel, as a fraction of
            that limb's reach. Makes the search prefer small moves.
        posture_weight (float): Cost weight on how comfortable the resulting
            body position is.
        heuristic_weight (float): Multiplier on the A* heuristic. 1.0 keeps
            the heuristic admissible and returns the cheapest beta by this
            module's cost, which in practice means the fewest jumped moves.
            Raising it explores fewer positions but takes the first sequence
            that reaches the top — measurably more dynos and less plausible
            betas — so it is a speed dial to reach for only when a route is
            too big to search, not a default.
        match_finish (bool): Whether topping out requires BOTH hands on the
            finish hold. True matches how a boulder problem is actually
            finished in a gym; False stops as soon as either hand touches it.
        dynamic_penalty (float): Extra cost for a move that has to be jumped.
        max_static_travel (float): How far a limb may travel and still be
            moved in contact, as a fraction of its reach. The other three
            limbs pin the torso, so a limb cannot cover much more than its
            own reach without the body being thrown — beyond this the move
            counts as a jump.
        max_dynamic_travel (float): The hard limit, as a fraction of reach.
            Past this the move is not plausible at all and is pruned.
    """

    max_states: int = 4000
    max_moves: int = 40
    max_start_positions: int = 8
    move_cost: float = 1.0
    reach_weight: float = 0.6
    posture_weight: float = 0.4
    heuristic_weight: float = 1.0
    match_finish: bool = True
    dynamic_penalty: float = 1.5
    max_static_travel: float = 1.0
    max_dynamic_travel: float = 1.6


@dataclass
class PlanResult:
    """
    The outcome of a search: a beta, or an honest explanation.

    Attributes:
        beta (Beta | None): The sequence found, or None. Never partial,
            never invented.
        reason (str): Empty when a beta was found; otherwise why not, in
            language the UI can show the user directly.
        states_explored (int): How many states were expanded.
        start_positions (int): How many feasible starting stances existed.
    """

    beta: Beta | None = None
    reason: str = ""
    states_explored: int = 0
    start_positions: int = 0

    @property
    def found(self) -> bool:
        """
        Whether a beta was found.

        Returns:
            bool: True if there is a beta to show.
        """
        return self.beta is not None


@dataclass(order=True)
class _QueueEntry:
    """
    One entry on the A* frontier, ordered by f and then by insertion order.

    Attributes:
        priority (float): f = g + h.
        counter (int): Insertion order, for deterministic tie-breaking.
        state (State): The state itself; excluded from ordering.
    """

    priority: float
    counter: int
    state: State = field(compare=False)


def plan_beta(
    route: Route,
    body: BodyModel,
    options: SearchOptions | None = None,
) -> PlanResult:
    """
    Search for a beta: single-limb moves from the start holds to the finish.

    Args:
        route (Route): The problem, with holds in image pixels and the
            calibrated pixel-per-centimetre scale.
        body (BodyModel): The climber's measurements.
        options (SearchOptions | None): Search tunables; the defaults are
            reasonable for a 5-20 hold problem.

    Returns:
        PlanResult: A beta, or a reason no beta was found. Never both.
    """
    return _Search(route, body, options or SearchOptions()).run()


class _Search:
    """
    One run of the planner over one route and one body.

    Kept as an object purely so the route, the pixel geometry, the hold
    lookup and the placement cache do not have to be threaded through every
    helper as arguments.

    Attributes:
        route (Route): The problem being planned.
        options (SearchOptions): Search tunables.
        pb (PixelBody): The climber's geometry in pixels.
        points (dict[str, Point]): Hold position by hold ID.
        hold_ids (list[str]): Every usable hold ID.
    """

    def __init__(self, route: Route, body: BodyModel, options: SearchOptions) -> None:
        """
        Prepare a search over one route.

        Args:
            route (Route): The problem to plan.
            body (BodyModel): The climber's measurements.
            options (SearchOptions): Search tunables.

        Returns:
            None
        """
        self.route = route
        self.options = options
        self.pb = to_pixels(body, route.scale_px_per_cm)
        usable = route.usable_holds
        self.points: dict[str, Point] = {hold.hold_id: hold.point for hold in usable}
        # Feet may use every usable hold; hands may not use foot-only ones.
        self.hold_ids: list[str] = [hold.hold_id for hold in usable]
        self.hand_hold_ids: list[str] = [hold.hold_id for hold in route.hand_holds]
        self._is_plausible = make_plausibility_check(route.wall_angle_deg)
        self._placements: dict[State, Placement | None] = {}
        self._partials: dict[tuple[str, ...], bool] = {}
        # How far a hand can get in one move — the edge length of the hold
        # graph, and the number every "out of reach" message is measured
        # against.
        self.hand_move_limit_px = options.max_dynamic_travel * self.pb.arm_reach
        self._hold_graph = self._build_hold_graph()
        self._hand_hops = self._hand_hop_counts()

    def _build_hold_graph(self) -> dict[str, list[str]]:
        """
        Join every pair of holds a hand could move between in one go.

        This is a HAND graph — it covers the holds a hand may use, skipping
        foot-only ones, because it exists to bound how many hand moves are
        left before the finish.

        Returns:
            dict[str, list[str]]: Neighbouring hold IDs per hold ID.
        """
        limit = self.hand_move_limit_px
        neighbours: dict[str, list[str]] = {hold_id: [] for hold_id in self.hand_hold_ids}
        for index, first in enumerate(self.hand_hold_ids):
            for second in self.hand_hold_ids[index + 1 :]:
                if self.points[first].distance_to(self.points[second]) <= limit:
                    neighbours[first].append(second)
                    neighbours[second].append(first)
        return neighbours

    def _hand_hop_counts(self) -> dict[str, int]:
        """
        Fewest hand moves from each hold to the finish, ignoring the body.

        A hand can only travel so far in one move, so the holds form a graph
        (see _build_hold_graph). Breadth-first search backwards from the
        finish gives a lower bound on the number of hand moves still to come
        from any hold — which is exactly what the A* heuristic wants, and far
        sharper than measuring raw distance.

        Holds with no path to the finish are simply absent from the result;
        a state whose hands are both on such holds can never finish and is
        dropped outright.

        Returns:
            dict[str, int]: Hop count per reachable hold ID.
        """
        hops = {self.route.finish_hold_id: 0}
        queue = [self.route.finish_hold_id]
        while queue:
            current = queue.pop(0)
            for neighbour in self._hold_graph[current]:
                if neighbour not in hops:
                    hops[neighbour] = hops[current] + 1
                    queue.append(neighbour)
        return hops

    def _reachable_from(self, sources: list[str]) -> set[str]:
        """
        Every hold a hand could chain to from a set of starting holds.

        Args:
            sources (list[str]): Hold IDs to start from.

        Returns:
            set[str]: The connected component containing them.
        """
        seen = set(sources)
        queue = list(sources)
        while queue:
            for neighbour in self._hold_graph[queue.pop(0)]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
        return seen

    def _chain_break_reason(self) -> str:
        """
        Explain why no chain of holds joins the start to the finish.

        Measures the actual gap that would have to be bridged — the closest
        approach between the holds the hands can chain to from the start and
        the holds that chain to the finish — and reports it in centimetres
        next to the per-move limit. Both numbers depend on the calibration
        scale, which is the other thing that produces this failure: a
        mis-measured line makes every gap on the wall wrong by the same
        factor.

        Returns:
            str: The message to show the user.
        """
        from_start = self._reachable_from(self.route.start_hold_ids)
        to_finish = set(self._hand_hops)
        scale = self.route.scale_px_per_cm

        gap_px = min(
            (
                self.points[near].distance_to(self.points[far])
                for near in from_start
                for far in to_finish
            ),
            default=0.0,
        )
        limit_cm = self.hand_move_limit_px / scale
        foot_only = len(self.hold_ids) - len(self.hand_hold_ids)
        foot_note = (
            f" Note {foot_only} of your holds are marked foot-only, so they do not count "
            "toward this chain — a hand cannot use them."
            if foot_only
            else ""
        )
        return (
            "the finish hold cannot be chained to from the start: no run of hand holds within "
            f"one hand-move of each other connects them. The nearest gap is {gap_px / scale:.0f} cm "
            f"and one hand-move covers at most {limit_cm:.0f} cm for this body. Either place a "
            "hold in that gap, or re-check the calibration line — a wrong scale makes every "
            f"distance on the wall wrong by the same factor.{foot_note}"
        )

    # ---------------------------------------------------------------- states

    def contacts(self, state: State) -> dict[Limb, Point]:
        """
        Turn a state into a contact point per limb.

        Args:
            state (State): The hold under each limb, in LIMBS order.

        Returns:
            dict[Limb, Point]: Where each limb is.
        """
        return {limb: self.points[hold] for limb, hold in zip(LIMBS, state, strict=True)}

    def placement(self, state: State) -> Placement | None:
        """
        The body position for a full four-limb state, computed once and cached.

        Args:
            state (State): The hold under each limb.

        Returns:
            Placement | None: The body position, or None if no torso
            position lets all four limbs reach plausibly.
        """
        if state in self._placements:
            return self._placements[state]

        contacts = self.contacts(state)
        result: Placement | None = None
        if contacts_plausible(contacts, self.pb) is None:
            result = place_body(contacts, self.pb, self._is_plausible)
        self._placements[state] = result
        return result

    def intermediate_ok(self, state: State, moving: Limb) -> bool:
        """
        Whether the climber can hold the wall on three points while one limb
        is in flight.

        Args:
            state (State): The state the move starts from.
            moving (Limb): The limb leaving its hold.

        Returns:
            bool: True if a feasible three-contact position exists.
        """
        index = LIMBS.index(moving)
        key = state[:index] + ("",) + state[index + 1 :]
        if key in self._partials:
            return self._partials[key]

        contacts = self.contacts(state)
        del contacts[moving]
        ok = (
            contacts_plausible(contacts, self.pb) is None
            and place_body(contacts, self.pb, self._is_plausible) is not None
        )
        self._partials[key] = ok
        return ok

    def is_goal(self, state: State) -> bool:
        """
        Whether the route is topped out.

        A boulder problem is finished when the finish hold is CONTROLLED, and
        in a gym that means both hands matched on it — touching it with one
        hand is not a send. So by default both hands have to be on it; set
        SearchOptions.match_finish false for the looser "a hand reached it".

        Args:
            state (State): The state to test.

        Returns:
            bool: True if this state finishes the route.
        """
        # State positions 0 and 1 are the hands, per the State alias above.
        finish = self.route.finish_hold_id
        if self.options.match_finish:
            return state[0] == finish and state[1] == finish
        return finish in (state[0], state[1])

    # ---------------------------------------------------------------- search

    def run(self) -> PlanResult:
        """
        Plan a beta for this route and body.

        Returns:
            PlanResult: The beta, or the reason there is not one.
        """
        if len(self.hold_ids) < 2:
            return PlanResult(reason="a route needs at least two holds to plan on")

        if self.route.finish_hold_id not in self._hand_hops:
            return PlanResult(
                reason="the finish hold is not on the route's usable holds"
            )

        starts = self.start_states()
        if not starts:
            return PlanResult(
                reason=(
                    "no starting position works: with these measurements there is no "
                    "pair of footholds from which both hands reach the start hold(s). "
                    "Try adding lower footholds, or re-check the calibration line."
                )
            )

        if all(math.isinf(self.heuristic(state)) for state in starts):
            return PlanResult(
                reason=self._chain_break_reason(), start_positions=len(starts)
            )

        goal, came_from, explored = self.astar(starts)
        if goal is None:
            hit_limit = explored >= self.options.max_states
            reason = (
                f"no beta found within the search limit ({self.options.max_states} body "
                "positions explored). The route may need more holds, or a larger limit."
                if hit_limit
                else (
                    f"no beta found: explored every reachable position ({explored} of them) "
                    "without a hand getting to the finish hold. The gap to the finish is "
                    "out of reach for this body — try adding intermediate holds."
                )
            )
            return PlanResult(
                reason=reason, states_explored=explored, start_positions=len(starts)
            )

        beta = self.reconstruct(goal, came_from)
        if beta is None:
            return PlanResult(
                reason="a sequence was found but its poses could not be rebuilt",
                states_explored=explored,
                start_positions=len(starts),
            )
        return PlanResult(
            beta=beta, states_explored=explored, start_positions=len(starts)
        )

    def start_states(self) -> list[State]:
        """
        Build the starting stances: hands on the start hold(s), feet wherever
        they can go.

        With one start hold both hands match on it; with two, the left hand
        takes the left one. Every ordered pair of footholds is tried and the
        most comfortable stances are kept.

        Returns:
            list[State]: Feasible starting states, best body position first.
        """
        start_ids = sorted(self.route.start_hold_ids, key=lambda hold: self.points[hold].x)
        if len(start_ids) == 1:
            left_hand = right_hand = start_ids[0]
        else:
            left_hand, right_hand = start_ids[0], start_ids[1]

        scored: list[tuple[float, State]] = []
        for left_foot in self.hold_ids:
            for right_foot in self.hold_ids:
                state: State = (left_hand, right_hand, left_foot, right_foot)
                placement = self.placement(state)
                if placement is not None:
                    scored.append((placement.cost, state))

        scored.sort(key=lambda item: (item[0], item[1]))
        return [state for _, state in scored[: self.options.max_start_positions]]

    def heuristic(self, state: State) -> float:
        """
        Optimistic estimate of the cost still to pay from a state.

        The fewest hand moves still needed (see _hand_hop_counts), each
        costing at least ``move_cost``.

        When the finish has to be matched, BOTH hands have to get there, and
        no single move advances both — so the two hop counts add, which is
        still admissible and much sharper than either alone. When it does
        not, only the nearer hand matters.

        Args:
            state (State): The state to estimate from.

        Returns:
            float: The estimated remaining cost; 0 at the goal, and infinity
            for a state from which the finish can never be reached.
        """
        left = self._hand_hops.get(state[0], _UNREACHABLE)
        right = self._hand_hops.get(state[1], _UNREACHABLE)
        hops = left + right if self.options.match_finish else min(left, right)
        if hops >= _UNREACHABLE:
            return math.inf
        return self.options.heuristic_weight * self.options.move_cost * hops

    def move_cost(
        self, travel: float, limb: Limb, placement: Placement, dynamic: bool
    ) -> float:
        """
        What one move costs.

        Args:
            travel (float): How far the limb moved, in pixels.
            limb (Limb): The limb that moved.
            placement (Placement): The body position it lands in.
            dynamic (bool): Whether the move had to be jumped.

        Returns:
            float: The move's cost.
        """
        options = self.options
        cost = options.move_cost
        cost += options.reach_weight * (travel / self.pb.reach(limb))
        cost += options.posture_weight * placement.cost
        if dynamic:
            cost += options.dynamic_penalty
        return cost

    def astar(
        self, starts: list[State]
    ) -> tuple[State | None, dict[State, Predecessor], int]:
        """
        Run A* from the seed stances until a hand reaches the finish hold.

        Args:
            starts (list[State]): The seed states.

        Returns:
            tuple[State | None, dict[State, Predecessor], int]: The goal
            state (or None), the predecessor map, and how many states were
            expanded.
        """
        options = self.options
        counter = 0
        frontier: list[_QueueEntry] = []
        best_cost: dict[State, float] = {}
        depth: dict[State, int] = {}
        came_from: dict[State, Predecessor] = {}

        for state in starts:
            best_cost[state] = 0.0
            depth[state] = 0
            heapq.heappush(frontier, _QueueEntry(self.heuristic(state), counter, state))
            counter += 1

        explored = 0
        visited: set[State] = set()

        while frontier and explored < options.max_states:
            entry = heapq.heappop(frontier)
            state = entry.state
            if state in visited:
                continue
            visited.add(state)
            explored += 1

            if self.is_goal(state):
                return state, came_from, explored

            if depth[state] >= options.max_moves:
                continue

            for successor, limb, dynamic, cost in self.successors(state):
                tentative = best_cost[state] + cost
                if successor in best_cost and tentative >= best_cost[successor]:
                    continue
                estimate = self.heuristic(successor)
                if math.isinf(estimate):
                    # Neither hand could ever chain from here to the finish.
                    continue
                best_cost[successor] = tentative
                depth[successor] = depth[state] + 1
                came_from[successor] = (state, limb, dynamic)
                heapq.heappush(
                    frontier, _QueueEntry(tentative + estimate, counter, successor)
                )
                counter += 1

        return None, came_from, explored

    def successors(self, state: State) -> list[tuple[State, Limb, bool, float]]:
        """
        Every plausible single-limb move out of a state.

        Args:
            state (State): The state to expand.

        Returns:
            list[tuple[State, Limb, bool, float]]: (next state, limb moved,
            whether it had to be jumped, cost of the move) for each move that
            survives pruning.
        """
        results: list[tuple[State, Limb, bool, float]] = []

        for index, limb in enumerate(LIMBS):
            current_hold = state[index]
            current_point = self.points[current_hold]
            reach = self.pb.reach(limb)
            # Feet can go anywhere; hands skip the foot-only holds.
            candidates = self.hand_hold_ids if limb in HANDS else self.hold_ids

            for hold_id in candidates:
                if hold_id == current_hold:
                    continue
                target = self.points[hold_id]
                travel = current_point.distance_to(target)

                # Cheapest test first: a limb cannot cover an unbounded
                # distance in one move however comfortable the end position
                # looks, and this prunes most successors before any placement
                # search runs.
                if travel > self.options.max_dynamic_travel * reach:
                    continue

                candidate: State = state[:index] + (hold_id,) + state[index + 1 :]  # type: ignore[assignment]
                placement = self.placement(candidate)
                if placement is None:
                    continue

                # A move is dynamic if it is too far to cover while staying in
                # contact, or if the other three limbs cannot hold the wall
                # while this one is off it.
                dynamic = travel > self.options.max_static_travel * reach or not (
                    self.intermediate_ok(state, limb)
                )

                results.append(
                    (candidate, limb, dynamic, self.move_cost(travel, limb, placement, dynamic))
                )

        return results

    # --------------------------------------------------------- reconstruction

    def reconstruct(
        self, goal: State, came_from: dict[State, Predecessor]
    ) -> Beta | None:
        """
        Walk the predecessor map back to the start and build the Beta.

        Args:
            goal (State): The state a hand reached the finish hold in.
            came_from (dict[State, Predecessor]): The predecessor map.

        Returns:
            Beta | None: The full beta, or None if a pose could not be built
            (which would mean a placement stopped being solvable — it should
            not happen, and is reported rather than papered over).
        """
        chain: list[State] = [goal]
        steps: list[tuple[Limb, bool]] = []
        while chain[-1] in came_from:
            previous, limb, dynamic = came_from[chain[-1]]
            steps.append((limb, dynamic))
            chain.append(previous)
        chain.reverse()
        steps.reverse()

        poses: list[Pose] = []
        for state in chain:
            placement = self.placement(state)
            if placement is None:
                return None
            hold_ids = dict(zip(LIMBS, state, strict=True))
            pose = build_pose(placement, hold_ids, self.pb)
            if pose is None:
                return None
            poses.append(pose)

        moves: list[Move] = []
        for index, (limb, dynamic) in enumerate(steps):
            before, after = poses[index], poses[index + 1]
            from_state, to_state = chain[index], chain[index + 1]
            limb_index = LIMBS.index(limb)
            technique, note = label_move(
                before=before,
                after=after,
                limb=limb,
                pb=self.pb,
                was_dynamic=dynamic,
            )
            moves.append(
                Move(
                    limb=limb,
                    from_hold_id=from_state[limb_index],
                    to_hold_id=to_state[limb_index],
                    technique=technique,
                    note=note,
                )
            )

        return Beta(route_id=self.route.route_id, poses=poses, moves=moves)
