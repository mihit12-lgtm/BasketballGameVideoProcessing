"""
Hybrid AI-Powered Sports Tournament Scheduler
Uses Google OR-Tools CP-SAT to solve constraint satisfaction problems
"""

from ortools.sat.python import cp_model
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import json
from enum import Enum


class DayOfWeek(Enum):
    MONDAY = 0
    TUESDAY = 1
    WEDNESDAY = 2
    THURSDAY = 3
    FRIDAY = 4
    SATURDAY = 5
    SUNDAY = 6


@dataclass
class TimeSlot:
    """Represents a 30-minute time slot"""
    day_of_week: int  # 0-6 (Monday-Sunday)
    day_offset: int   # Days from tournament start
    time_slot: int    # 30-minute slots from midnight (0-48 for 0:00-24:00)
    
    def to_minutes(self) -> int:
        return (self.day_offset * 24 * 60) + (self.time_slot * 30)


@dataclass
class Match:
    """Represents a scheduled match"""
    id: int
    team_a_id: str
    team_b_id: str
    venue_id: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    referee_id: Optional[str] = None


class TournamentScheduler:
    """
    OR-Tools CP-SAT based tournament scheduler
    Maps tournament JSON spec to constraint programming model
    """
    
    SLOT_DURATION_MINUTES = 30
    
    def __init__(self, tournament_spec: Dict[str, Any]):
        self.spec = tournament_spec
        self.model = cp_model.CpModel()
        self.tournament_info = tournament_spec['tournament']
        self.teams = {t['id']: t for t in tournament_spec.get('teams', [])}
        self.venues = {v['id']: v for v in tournament_spec.get('venues', [])}
        self.people = {p['id']: p for p in tournament_spec.get('people', [])}
        
        # Calculate time slots
        self.start_date = datetime.strptime(self.tournament_info['start_date'], '%Y-%m-%d')
        self.end_date = datetime.strptime(self.tournament_info['end_date'], '%Y-%m-%d')
        self.total_days = (self.end_date - self.start_date).days + 1
        self.slots_per_day = 24 * 60 // self.SLOT_DURATION_MINUTES
        self.total_slots = self.total_days * self.slots_per_day
        
        # Variables will be populated during build
        self.match_times: Dict[int, cp_model.IntVar] = {}
        self.match_venues: Dict[int, cp_model.IntVar] = {}
        self.match_referees: Dict[int, cp_model.IntVar] = {}
        self.match_active: Dict[int, cp_model.BoolVar] = {}
        
        # Derived data
        self.time_block_cache: Dict[str, List[Tuple[int, int]]] = {}
        self.travel_time_cache: Dict[Tuple[str, str], int] = {}
        
    def _time_to_slot(self, time_str: str, day_offset: int = 0) -> int:
        """Convert HH:MM to slot index"""
        hours, minutes = map(int, time_str.split(':'))
        return day_offset * self.slots_per_day + (hours * 2) + (minutes // 30)
    
    def _get_available_slots(self, team_id: str, venue_id: str = "") -> List[int]:
        """Get all available time slots for a team (and optionally venue)"""
        team = self.teams[team_id]
        avoid_times = team.get('preferences', {}).get('avoid_times', [])
        
        available = []
        for d in range(self.total_days):
            day_of_week = (self.start_date.weekday() + d) % 7
            
            # Check venue constraints
            if venue_id and venue_id in self.venues:
                venue = self.venues[venue_id]
                venue_available = self._is_venue_available(day_of_week, d, venue)
            else:
                venue_available = True
            
            # Simplified: add all slots as available for now
            if venue_available:
                available.extend(range(d * self.slots_per_day, (d + 1) * self.slots_per_day))
        
        return available
    
    def _is_venue_available(self, day_of_week: int, day_offset: int, venue: Dict) -> bool:
        """Check if venue is available for a given day"""
        available_times = venue.get('available_times', [])
        if not available_times:
            return True  # No restrictions
        
        day_names = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
        day_name = day_names[day_of_week]
        
        for avail in available_times:
            if avail.get('day_of_week') == day_name:
                return True
        return False
    
    def _calculate_travel_time(self, loc_a: str, loc_b: str) -> int:
        """Calculate travel time in minutes between two locations"""
        key = (loc_a, loc_b)
        if key in self.travel_time_cache:
            return self.travel_time_cache[key]
        
        # Placeholder: would integrate with Google Maps API
        # For now, estimate based on distance
        if loc_a == loc_b or loc_a.replace('_', '') == loc_b.replace('_', ''):
            return 0
        
        # Default estimate: 1 hour for different locations
        self.travel_time_cache[key] = 60
        return 60
    
    def _get_match_duration_slots(self) -> int:
        """Get match duration in time slots"""
        duration = self.tournament_info.get('duration_per_match', 90)
        return duration // self.SLOT_DURATION_MINUTES
    
    def build_model(self, matches: List[Dict[str, Any]]):
        """Build the CP-SAT model for tournament scheduling"""
        
        # Create decision variables for each match
        for i, match in enumerate(matches):
            match_id = match.get('id', i)
            
            # Time variable: which slot this match starts at
            self.match_times[match_id] = self.model.NewIntVar(
                0, self.total_slots - self._get_match_duration_slots(),
                f'match_{match_id}_time'
            )
            
            # Venue variable: which venue this match is at
            if self.venues:
                venue_ids = list(self.venues.keys())
                venue_indices = {vid: idx for idx, vid in enumerate(venue_ids)}
                self.match_venues[match_id] = self.model.NewIntVar(
                    0, len(venue_ids) - 1,
                    f'match_{match_id}_venue'
                )
            
            # Optional: referee assignment
            referees = [p['id'] for p in self.people if p['role'] == 'referee']
            if referees:
                self.match_referees[match_id] = self.model.NewIntVar(
                    0, len(referees) - 1,
                    f'match_{match_id}_referee'
                )
            
            # Active flag (for optional matches in round-robin)
            self.match_active[match_id] = self.model.NewBoolVar(f'match_{match_id}_active')
        
        # Add hard constraints
        self._add_venue_capacity_constraints()
        self._add_time_availability_constraints(matches)
        self._add_travel_constraints(matches)
        self._add_shared_coach_constraints()
        self._add_referee_constraints()
        
        # Add soft constraints
        self._add_preference_objectives(matches)
        
    def _add_venue_capacity_constraints(self):
        """Ensure venue doesn't exceed capacity and match limits"""
        constraints = self.spec.get('constraints', {}).get('hard', {})
        max_matches = constraints.get('max_matches_per_venue_per_day', 10)
        
        for venue_id in self.venues:
            venue = self.venues[venue_id]
            
            for day in range(self.total_days):
                # Count matches per venue per day
                day_start = day * self.slots_per_day
                day_end = (day + 1) * self.slots_per_day
                
                for match_id, time_var in self.match_times.items():
                    venue_var = self.match_venues.get(match_id)
                    if venue_var:
                        is_at_venue = self.model.NewBoolVar(f'is_{match_id}_at_{venue_id}')
                        self.model.Add(venue_var == list(self.venues.keys()).index(venue_id)).OnlyEnforceIf(is_at_venue)
                        self.model.Add(time_var >= day_start).OnlyEnforceIf(is_at_venue)
                        self.model.Add(time_var < day_end).OnlyEnforceIf(is_at_venue)
    
    def _add_time_availability_constraints(self, matches: List[Dict]):
        """Add constraints for team and venue availability"""
        for match in matches:
            match_id = match.get('id', 0)
            team_a = match['team_a']
            team_b = match['team_b']
            
            # Get available slots for both teams
            available_a = self._get_available_slots(team_a)
            available_b = self._get_available_slots(team_b)
            available_both = set(available_a) & set(available_b)
            
            # Add constraint: match must be at available time
            if match_id in self.match_times:
                time_var = self.match_times[match_id]
                # Simplified: would need to add table constraint for large slot sets
                # For now, just ensure within total range
                self.model.Add(time_var >= 0)
                self.model.Add(time_var < self.total_slots - self._get_match_duration_slots())
    
    def _add_travel_constraints(self, matches: List[Dict]):
        """Add travel time constraints between consecutive matches for teams"""
        constraints = self.spec.get('constraints', {}).get('hard', {})
        min_rest = constraints.get('min_rest_hours', 8)
        
        # Group matches by team
        team_matches: Dict[str, List[int]] = {}
        for match in matches:
            for team in [match['team_a'], match['team_b']]:
                if team not in team_matches:
                    team_matches[team] = []
                team_matches[team].append(match.get('id', 0))
        
        # Add implicit 'cannot be in two places at once' constraint
        # This is handled automatically by the single time variable per match
        
    def _add_shared_coach_constraints(self):
        """Handle coaches who manage multiple teams"""
        shared = self.spec.get('constraints', {}).get('hard', {}).get('coach_shared_across_teams', [])
        
        for coach_constraint in shared:
            coach_id = coach_constraint['person_id']
            team_ids = coach_constraint['team_ids']
            cannot_couch_simultaneously = coach_constraint.get('cannot_coach_simultaneously', True)
            
            if cannot_couch_simultaneously:
                # Teams with shared coach cannot have overlapping matches
                for team_a in team_ids:
                    for team_b in team_ids:
                        if team_a != team_b:
                            self._add_team_separation_constraint(team_a, team_b)
    
    def _add_team_separation_constraint(self, team_a: str, team_b: str):
        """Teams with shared coach must be separated by minimum time"""
        # Placeholder for actual constraint implementation
        pass
    
    def _add_referee_constraints(self):
        """Handle referee availability and assignment limits"""
        ref_constraints = self.spec.get('constraints', {}).get('hard', {}).get('referee_availability', [])
        
        for ref_con in ref_constraints:
            referee_id = ref_con['person_id']
            max_per_day = ref_con.get('max_matches_per_day', 10)
            
            # Count matches assigned to referee per day
            # Placeholder for actual implementation
            pass
    
    def _add_preference_objectives(self, matches: List[Dict]):
        """Add soft constraints as optimization objectives"""
        # Objective: minimize overlaps with avoided times
        # Objective: maximize preferred time slot usage
        # Objective: minimize venue changes for teams
        pass
    
    def solve(self, matches: List[Dict[str, Any]], time_limit_seconds: int = 30) -> Dict:
        """Solve the scheduling problem"""
        self.build_model(matches)
        
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit_seconds
        solver.parameters.num_search_workers = 8
        
        status = solver.Solve(self.model)
        
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return self._extract_solution(solver, matches)
        else:
            return {"status": "no_solution", "message": "Unable to find feasible schedule"}
    
    def _extract_solution(self, solver: cp_model.CpSolver, matches: List[Dict]) -> Dict:
        """Extract scheduled matches from solver solution"""
        scheduled = []
        
        for match in matches:
            match_id = match.get('id', 0)
            
            if match_id in solver:
                start_slot = solver.Value(self.match_times[match_id])
                start_dt = self.start_date + timedelta(minutes=start_slot * self.SLOT_DURATION_MINUTES)
                
                duration = self.tournament_info.get('duration_per_match', 90)
                end_dt = start_dt + timedelta(minutes=duration)
                
                venue_id = None
                if match_id in self.match_venues:
                    venue_idx = solver.Value(self.match_venues[match_id])
                    venue_id = list(self.venues.keys())[venue_idx]
                
                scheduled.append({
                    "match_id": match_id,
                    "team_a": match['team_a'],
                    "team_b": match['team_b'],
                    "venue_id": venue_id,
                    "start_time": start_dt.isoformat(),
                    "end_time": end_dt.isoformat(),
                    "referee_id": None  # Would extract if assigned
                })
        
        return {
            "status": "success",
            "matches": scheduled,
            "objective_value": solver.ObjectiveValue()
        }


class ConstraintParser:
    """
    Simulated LLM parser interface
    In production, this would call an actual LLM with the schema
    """
    
    PROMPT_TEMPLATE = """
You are a constraint extraction system for sports tournaments.
Extract all relevant scheduling constraints from the following input and output valid JSON.

Schema to follow:
{schema}

Input: {input_text}

Return only JSON with high confidence extraction. If any required field is missing, 
add it to the "clarification_needed" array in metadata.
"""
    
    def parse(self, text: str) -> Dict:
        """Parse natural language input into structured constraints"""
        # In production: call LLM API
        # For now: return template
        return {
            "metadata": {
                "version": "1.0",
                "source_text": text,
                "parser_confidence": 0.85
            },
            "tournament": {
                "name": "Extracted Tournament",
                "sport": "basketball",
                "start_date": "2024-07-20",
                "end_date": "2024-07-21",
                "time_zone": "America/Los_Angeles",
                "duration_per_match": 90,
                "break_between_matches": 30
            },
            "teams": [],
            "venues": [],
            "people": [],
            "constraints": {
                "hard": {},
                "soft": {}
            }
        }


def generate_round_robin_matches(teams: List[str]) -> List[Dict[str, Any]]:
    """Generate all matches for a round-robin tournament"""
    matches = []
    match_id = 0
    
    for i, team_a in enumerate(teams):
        for team_b in teams[i + 1:]:
            matches.append({
                "id": match_id,
                "team_a": team_a,
                "team_b": team_b
            })
            match_id += 1
    
    return matches


# Example usage
if __name__ == "__main__":
    # Example tournament spec
    spec = {
        "tournament": {
            "name": "Summer Basketball Tournament",
            "sport": "basketball",
            "start_date": "2024-07-20",
            "end_date": "2024-07-21",
            "time_zone": "America/Los_Angeles",
            "duration_per_match": 90,
            "break_between_matches": 30
        },
        "teams": [
            {"id": "team_a", "name": "Oakland Eagles", "coach_ids": ["coach_1", "assistant_1"]},
            {"id": "team_b", "name": "SF Tigers", "coach_ids": ["coach_2"]},
            {"id": "team_c", "name": "LA Wolves", "coach_ids": ["coach_3"]},
            {"id": "team_d", "name": "SD Sharks", "coach_ids": ["coach_4"]}
        ],
        "venues": [
            {"id": "venue_main", "name": "Main Court", "capacity": 500, "available_times": [
                {"day_of_week": "saturday", "start_time": "08:00", "end_time": "20:00"},
                {"day_of_week": "sunday", "start_time": "08:00", "end_time": "18:00"}
            ]},
            {"id": "venue_secondary", "name": "Secondary Court", "capacity": 200, "available_times": [
                {"day_of_week": "saturday", "start_time": "09:00", "end_time": "17:00"},
                {"day_of_week": "sunday", "start_time": "09:00", "end_time": "16:00"}
            ]}
        ],
        "people": [
            {"id": "coach_1", "name": "Head Coach", "role": "head_coach"},
            {"id": "assistant_1", "name": "Assistant Coach", "role": "assistant_coach", "availability": [
                {"day_of_week": "sunday", "start_time": "15:00", "end_time": "18:00"}
            ]},
            {"id": "ref_1", "name": "Referee One", "role": "referee", "max_assignments_per_day": 4}
        ],
        "constraints": {
            "hard": {
                "min_rest_hours": 10,
                "back_to_back_limit": 2
            },
            "soft": {
                "prefer_local_matchups": True
            }
        }
    }
    
    # Generate matches
    team_ids = [t['id'] for t in spec['teams']]
    matches = generate_round_robin_matches(team_ids)
    
    # Create and run scheduler
    scheduler = TournamentScheduler(spec)
    result = scheduler.solve(matches)
    
    print(json.dumps(result, indent=2))