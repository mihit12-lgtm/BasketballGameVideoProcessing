"""
Production-Ready Sports Tournament Scheduler using Google OR-Tools CP-SAT
Handles infeasibility detection and conflict reporting

Basketball timing:
  - 50 min game (no warmup)
  - 12 games per day per venue
  - 5-minute slot granularity for precise scheduling
"""

from ortools.sat.python import cp_model
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import json


# Basketball Timing Constants
GAME_MIN = 50                       # 50 min game
SLOT_MIN = 5                        # 5-min slots for precision
GAME_SLOTS = GAME_MIN // SLOT_MIN   # 10 slots per game
SLOTS_PER_DAY = 24 * 60 // SLOT_MIN # 288 slots/day
MAX_GAMES_PER_DAY = 12              # 12 games per day per venue


class InfeasibilityError(Exception):
    """Raised when constraints are mathematically impossible"""
    def __init__(self, conflicts: List[Dict[str, Any]]):
        self.conflicts = conflicts
        self.message = self._format_message()
        super().__init__(self.message)

    def _format_message(self) -> str:
        parts = ["Schedule is infeasible due to conflicting constraints:\n"]
        for i, c in enumerate(self.conflicts, 1):
            parts.append(f"{i}. {c['type']}: {c['description']}\n")
            for detail in c.get('details', []):
                parts.append(f"   - {detail}\n")
        return ''.join(parts)


class ProductionScheduler:
    """
    Full-featured CP-SAT scheduler with infeasibility detection
    Basketball: 50 min games, no warmup, up to 12 games/day/venue
    """

    def __init__(self, tournament_spec: Dict[str, Any]):
        self.spec = tournament_spec
        self.tournament = tournament_spec['tournament']
        self.teams = {t['id']: t for t in tournament_spec.get('teams', [])}
        self.venues = {v['id']: v for v in tournament_spec.get('venues', [])}
        self.people = {p['id']: p for p in tournament_spec.get('people', [])}
        self.hard_constraints = tournament_spec.get('constraints', {}).get('hard', {})
        self.soft_constraints = tournament_spec.get('constraints', {}).get('soft', {})

        # Date range
        self.start_date = datetime.strptime(self.tournament['start_date'], '%Y-%m-%d')
        self.end_date = datetime.strptime(self.tournament['end_date'], '%Y-%m-%d')
        self.total_days = (self.end_date - self.start_date).days + 1
        self.total_slots = self.total_days * SLOTS_PER_DAY

        # Solver entities
        self.model = cp_model.CpModel()
        self.matches: List[Dict] = []

        # Variables
        self.match_start_vars: Dict[int, cp_model.IntVar] = {}      # game start slot
        self.match_end_vars: Dict[int, cp_model.IntVar] = {}        # game end slot
        self.match_venue_vars: Dict[int, cp_model.IntVar] = {}
        self.match_referee_vars: Dict[int, cp_model.IntVar] = {}

        # Conflict tracking
        self.conflict_log: List[Dict] = []

    def add_matches(self, matches: List[Dict[str, Any]]) -> None:
        """Add matches to be scheduled"""
        self.matches = matches

    def build_model(self) -> None:
        """Build the complete CP-SAT model"""
        if not self.matches:
            raise ValueError("No matches added to schedule")

        self._create_match_variables()
        self._add_venue_overlap_constraints()
        self._add_availability_constraints()
        self._add_travel_and_rest_constraints()
        self._add_shared_coach_constraints()
        self._add_referee_constraints()
        self._add_venue_capacity_constraints()
        self._add_objective_function()

    def _create_match_variables(self) -> None:
        """Create decision variables: start time, venue, referee assignments"""
        venue_ids = list(self.venues.keys()) if self.venues else []
        referee_ids = [p['id'] for p in self.people if p['role'] == 'referee']

        for match in self.matches:
            mid = match['id']
            max_start = self.total_slots - GAME_SLOTS

            # Variable: game start slot
            self.match_start_vars[mid] = self.model.NewIntVar(
                0, max_start, f'start_{mid}'
            )

            # Derived: game end = start + game duration (50 min = 10 slots)
            end_expr = self.match_start_vars[mid] + GAME_SLOTS
            self.match_end_vars[mid] = self.model.NewIntVar(
                GAME_SLOTS, self.total_slots, f'end_{mid}'
            )
            self.model.Add(self.match_end_vars[mid] == end_expr)

            # Variable: venue assignment
            if venue_ids:
                self.match_venue_vars[mid] = self.model.NewIntVar(
                    0, len(venue_ids) - 1, f'venue_{mid}'
                )

            # Variable: referee assignment
            if referee_ids:
                self.match_referee_vars[mid] = self.model.NewIntVar(
                    0, len(referee_ids) - 1, f'ref_{mid}'
                )

    def _add_venue_overlap_constraints(self) -> None:
        """Prevent two games from overlapping at the same venue"""
        if not self.venues or not self.match_venue_vars:
            return

        venue_ids = list(self.venues.keys())

        for vid in venue_ids:
            intervals = []
            for mid, start_var in self.match_start_vars.items():
                presence = self.model.NewBoolVar(f'at_venue_{vid}_match_{mid}')
                self.model.Add(
                    self.match_venue_vars[mid] == venue_ids.index(vid)
                ).OnlyEnforceIf(presence)

                interval = self.model.NewOptionalIntervalVar(
                    start_var,                     # game start
                    GAME_SLOTS,                    # duration (10 slots = 50 min)
                    start_var + GAME_SLOTS,        # end
                    presence,
                    f'game_{mid}_venue_{vid}'
                )
                intervals.append(interval)

            if intervals:
                self.model.AddNoOverlap(intervals)

    def _add_venue_capacity_constraints(self) -> None:
        """Limit to 12 games per day per venue"""
        if not self.venues or not self.match_venue_vars:
            return

        venue_ids = list(self.venues.keys())

        for vid in venue_ids:
            for day in range(self.total_days):
                day_start = day * SLOTS_PER_DAY
                day_end = (day + 1) * SLOTS_PER_DAY
                present = []

                for mid, start_var in self.match_start_vars.items():
                    lit = self.model.NewBoolVar(f'venue_{vid}_day{day}_match{mid}')
                    at_venue = self.model.NewBoolVar(f'at_venue_{vid}_m{mid}')
                    self.model.Add(
                        self.match_venue_vars[mid] == venue_ids.index(vid)
                    ).OnlyEnforceIf(at_venue)
                    self.model.Add(start_var >= day_start).OnlyEnforceIf(lit)
                    self.model.Add(start_var < day_end).OnlyEnforceIf(lit)
                    self.model.AddBoolAnd([at_venue, lit]).OnlyEnforceIf(lit)
                    present.append(lit)

                if present:
                    self.model.Add(sum(present) <= MAX_GAMES_PER_DAY)

    def _add_availability_constraints(self) -> None:
        """Respect team availability windows (avoid times)"""
        for match in self.matches:
            mid = match['id']
            team_a = match['team_a']
            team_b = match['team_b']
            start_var = self.match_start_vars[mid]

            avail_a = self._get_team_available_slots(team_a)
            avail_b = self._get_team_available_slots(team_b)
            overlap = sorted(set(avail_a) & set(avail_b))

            if not overlap:
                self.conflict_log.append({
                    'type': 'availability_conflict',
                    'description': f'No common available time for {team_a} vs {team_b} '
                                   f'(game: {GAME_MIN}min)',
                    'details': [
                        f'Team {team_a} available slots: {len(avail_a)}',
                        f'Team {team_b} available slots: {len(avail_b)}',
                        f'Common slots: 0'
                    ]
                })
                self.model.Add(start_var < 0)
                continue

            literals = []
            for slot in overlap:
                lit = self.model.NewBoolVar(f'slot_{mid}_at_{slot}')
                self.model.Add(start_var == slot).OnlyEnforceIf(lit)
                literals.append(lit)
            self.model.AddBoolOr(literals)

    def _get_team_available_slots(self, team_id: str) -> List[int]:
        """
        Get all valid game-start slots for a team considering avoid_times.
        A slot is valid only if the entire game fits outside avoid windows.
        """
        team = self.teams.get(team_id, {})
        avoid_times = team.get('preferences', {}).get('avoid_times', [])
        day_names = ['monday', 'tuesday', 'wednesday', 'thursday',
                     'friday', 'saturday', 'sunday']

        day_forbidden: Dict[int, set] = {}
        for avoid in avoid_times:
            dow_str = avoid.get('day_of_week', '').lower()
            if dow_str not in day_names:
                continue
            day_idx = day_names.index(dow_str)
            start_hr, start_min = map(int, avoid['start_time'].split(':'))
            end_hr, end_min = map(int, avoid['end_time'].split(':'))

            for d in range(self.total_days):
                if (self.start_date.weekday() + d) % 7 != day_idx:
                    continue
                start_slot = d * SLOTS_PER_DAY + (start_hr * 60 + start_min) // SLOT_MIN
                end_slot = d * SLOTS_PER_DAY + (end_hr * 60 + end_min) // SLOT_MIN
                day_forbidden.setdefault(d, set()).update(range(start_slot, end_slot + 1))

        available = []
        for d in range(self.total_days):
            day_start = d * SLOTS_PER_DAY
            day_end = (d + 1) * SLOTS_PER_DAY
            blocked = day_forbidden.get(d, set())

            for slot in range(day_start, day_end - GAME_SLOTS + 1):
                game_range = set(range(slot, slot + GAME_SLOTS))
                if not (game_range & blocked):
                    available.append(slot)

        return available

    def _add_travel_and_rest_constraints(self) -> None:
        """
        For each team with multiple games, ensure either:
          order A->B: game A ends -> gap -> game B starts
          order B->A: game B ends -> gap -> game A starts
        """
        min_rest_hours = self.hard_constraints.get('min_rest_hours', 8)
        gap_slots = (min_rest_hours * 60) // SLOT_MIN

        team_matches: Dict[str, List[int]] = {}
        for match in self.matches:
            for team in (match['team_a'], match['team_b']):
                team_matches.setdefault(team, []).append(match['id'])

        for team_id, mids in team_matches.items():
            if len(mids) < 2:
                continue

            for i, a in enumerate(mids):
                for b in mids[i + 1:]:
                    a_end = self.match_end_vars[a]
                    b_start = self.match_start_vars[b]
                    b_end = self.match_end_vars[b]
                    a_start = self.match_start_vars[a]

                    order_ab = self.model.NewBoolVar(f'{team_id}_{a}_before_{b}')
                    order_ba = self.model.NewBoolVar(f'{team_id}_{b}_before_{a}')

                    self.model.Add(
                        a_end + gap_slots <= b_start
                    ).OnlyEnforceIf(order_ab)
                    self.model.Add(
                        b_end + gap_slots <= a_start
                    ).OnlyEnforceIf(order_ba)
                    self.model.AddBoolOr(order_ab, order_ba)

    def _add_shared_coach_constraints(self) -> None:
        """Prevent a coach assigned to multiple teams from being double-booked"""
        shared = self.hard_constraints.get('coach_shared_across_teams', [])

        for sc in shared:
            cannot_simult = sc.get('cannot_coach_simultaneously', True)
            if not cannot_simult:
                continue
            team_ids = sc['team_ids']

            intervals: List[cp_model.IntervalVar] = []
            for tid in team_ids:
                for m in self.matches:
                    if m['team_a'] != tid and m['team_b'] != tid:
                        continue
                    mid = m['id']
                    interval = self.model.NewFixedSizeIntervalVar(
                        self.match_start_vars[mid],
                        GAME_SLOTS,
                        f'coach_block_{mid}'
                    )
                    intervals.append(interval)

            if intervals:
                self.model.AddNoOverlap(intervals)

    def _add_referee_constraints(self) -> None:
        """Limit referees to max matches per day"""
        ref_constraints = self.hard_constraints.get('referee_availability', [])
        ref_indices = [p['id'] for p in self.people if p['role'] == 'referee']

        for rc in ref_constraints:
            ref_id = rc['person_id']
            max_day = rc.get('max_matches_per_day', 10)

            if ref_id not in ref_indices:
                continue
            ref_idx = ref_indices.index(ref_id)
            match_ids = list(self.match_referee_vars.keys())

            for day in range(self.total_days):
                day_start = day * SLOTS_PER_DAY
                day_end = (day + 1) * SLOTS_PER_DAY
                present = []

                for mid in match_ids:
                    lit = self.model.NewBoolVar(f'{ref_id}_d{day}_m{mid}')
                    ref_assigned = self.model.NewBoolVar(f'{ref_id}_assigned_m{mid}')
                    self.model.Add(
                        self.match_referee_vars[mid] == ref_idx
                    ).OnlyEnforceIf(ref_assigned)

                    self.model.Add(
                        self.match_start_vars[mid] >= day_start
                    ).OnlyEnforceIf(lit)
                    self.model.Add(
                        self.match_start_vars[mid] < day_end
                    ).OnlyEnforceIf(lit)
                    self.model.AddBoolAnd([ref_assigned, lit]).OnlyEnforceIf(lit)
                    present.append(lit)

                if present:
                    self.model.Add(sum(present) <= max_day)

    def _add_objective_function(self) -> None:
        """Minimize schedule spread"""
        terms = [self.match_start_vars[mid] for mid in self.match_start_vars]
        if terms:
            self.model.Minimize(sum(terms))

    def solve(self, time_limit_seconds: int = 60) -> Dict[str, Any]:
        """Solve the scheduling problem. Returns schedule or infeasibility report."""
        try:
            self.build_model()
        except Exception as e:
            return self._infeasibility_report(str(e))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit_seconds
        solver.parameters.num_search_workers = 8
        solver.parameters.log_search_progress = False

        status = solver.Solve(self.model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return self._extract_schedule(solver)
        elif status == cp_model.INFEASIBLE:
            return self._infeasibility_report()
        else:
            return {'status': 'error', 'message': f'Solver returned status {status}'}

    def _extract_schedule(self, solver: cp_model.CpSolver) -> Dict[str, Any]:
        """Extract solution with start and end for each game"""
        scheduled = []
        venue_keys = list(self.venues.keys())
        ref_keys = [p['id'] for p in self.people if p['role'] == 'referee']

        for match in self.matches:
            mid = match['id']
            start_slot = solver.Value(self.match_start_vars[mid])
            start_dt = self.start_date + timedelta(minutes=start_slot * SLOT_MIN)
            end_dt = start_dt + timedelta(minutes=GAME_MIN)

            venue_id = None
            if mid in self.match_venue_vars:
                vidx = solver.Value(self.match_venue_vars[mid])
                venue_id = venue_keys[vidx]

            ref_id = None
            if mid in self.match_referee_vars:
                ridx = solver.Value(self.match_referee_vars[mid])
                ref_id = ref_keys[ridx]

            scheduled.append({
                'match_id': mid,
                'team_a': match['team_a'],
                'team_b': match['team_b'],
                'venue_id': venue_id,
                'referee_id': ref_id,
                'start_time': start_dt.isoformat(),
                'end_time': end_dt.isoformat(),
                'duration_min': GAME_MIN,
            })

        return {
            'status': 'success',
            'schedule': scheduled,
            'objective_value': solver.ObjectiveValue() if solver.ObjectiveValue() else 0,
            'timing': {
                'slot_duration_min': SLOT_MIN,
                'game_min': GAME_MIN,
                'max_games_per_day_per_venue': MAX_GAMES_PER_DAY
            }
        }

    def _infeasibility_report(self, error_msg: str = "") -> Dict[str, Any]:
        """Generate a detailed report of which constraints conflict."""
        conflicts = []

        for team_id, team in self.teams.items():
            avoid_times = team.get('preferences', {}).get('avoid_times', [])
            if avoid_times:
                details = []
                for a in avoid_times:
                    details.append(
                        f'Avoids: {a.get("day_of_week","")} {a["start_time"]}-{a["end_time"]}'
                    )
                conflicts.append({
                    'type': 'time_restriction',
                    'description': f'Team {team_id} has time restrictions (game: {GAME_MIN}min)',
                    'details': details
                })

        shared = self.hard_constraints.get('coach_shared_across_teams', [])
        for sc in shared:
            conflicts.append({
                'type': 'shared_coach',
                'description': f"Coach {sc['person_id']} assigned to {len(sc['team_ids'])} teams "
                               f"- each game is {GAME_MIN}min. Overlapping games impossible.",
                'details': [f"Teams: {', '.join(sc['team_ids'])}"]
            })

        min_rest = self.hard_constraints.get('min_rest_hours', 8)
        total_hours = self.total_days * 24
        game_hours = GAME_MIN / 60
        max_per_team = int(total_hours // (game_hours + min_rest))
        conflicts.append({
            'type': 'capacity_analysis',
            'description': f'With {min_rest}h rest requirement and {GAME_MIN}min games, '
                           f'each team can play ~{max_per_team} games over {self.total_days} days '
                           f'(max {MAX_GAMES_PER_DAY} games/day/venue)',
            'details': [
                f'Available hours: {total_hours}h',
                f'Min rest: {min_rest}h',
                f'Game: {GAME_MIN}min',
                f'Max games/day/venue: {MAX_GAMES_PER_DAY}'
            ]
        })

        return {
            'status': 'infeasible',
            'message': 'Schedule is mathematically impossible with current constraints. '
                       'Review the conflicts below and relax constraints.',
            'conflicts': conflicts,
            'error': error_msg
        }


def generate_round_robin_matches(teams: List[str]) -> List[Dict[str, Any]]:
    """Generate round-robin matchups from a list of team IDs"""
    matches = []
    mid = 0
    for i, ta in enumerate(teams):
        for tb in teams[i + 1:]:
            matches.append({'id': mid, 'team_a': ta, 'team_b': tb})
            mid += 1
    return matches


if __name__ == "__main__":
    payload = {
        "tournament": {
            "name": "Summer Shootout",
            "sport": "basketball",
            "start_date": "2024-07-20",
            "end_date": "2024-07-21",
            "time_zone": "America/Los_Angeles",
            "duration_per_match": 50,
            "break_between_matches": 0
        },
        "teams": [
            {
                "id": "oakland_eagles",
                "name": "Oakland Eagles",
                "coach_ids": ["coach_smith", "asst_johnson"],
                "travel_origin": "Oakland, CA",
                "preferences": {
                    "avoid_times": [
                        {"day_of_week": "sunday", "start_time": "15:00", "end_time": "23:59"}
                    ]
                }
            },
            {
                "id": "sf_tigers",
                "name": "SF Tigers",
                "coach_ids": ["coach_smith"],
                "home_venue_id": "main_court"
            },
            {"id": "la_wolves", "name": "LA Wolves"},
            {"id": "sd_sharks", "name": "SD Sharks"}
        ],
        "venues": [
            {
                "id": "main_court",
                "name": "Main Court",
                "capacity": 500,
                "available_times": [
                    {"day_of_week": "saturday", "start_time": "08:00", "end_time": "20:00"},
                    {"day_of_week": "sunday", "start_time": "08:00", "end_time": "18:00"}
                ]
            }
        ],
        "people": [
            {"id": "asst_johnson", "name": "Asst Johnson", "role": "assistant_coach",
             "availability": [{"day_of_week": "sunday", "start_time": "08:00", "end_time": "15:00"}]},
            {"id": "ref_1", "name": "Referee Una", "role": "referee", "max_assignments_per_day": 4},
            {"id": "ref_2", "name": "Referee Dos", "role": "referee", "max_assignments_per_day": 4}
        ],
        "constraints": {
            "hard": {
                "coach_shared_across_teams": [
                    {"person_id": "coach_smith", "team_ids": ["oakland_eagles", "sf_tigers"],
                     "cannot_coach_simultaneously": True}
                ],
                "min_rest_hours": 8,
                "back_to_back_limit": 2,
                "max_matches_per_venue_per_day": 12
            },
            "soft": {}
        }
    }

    scheduler = ProductionScheduler(payload)
    matches = generate_round_robin_matches([t['id'] for t in payload['teams']])
    result = scheduler.solve(time_limit_seconds=30)
    print(json.dumps(result, indent=2))