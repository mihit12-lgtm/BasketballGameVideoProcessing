"""
End-to-End Example: Hybrid AI Sports Scheduler
Demonstrates the full pipeline from natural language to scheduled matches
"""

import json
from tournament_scheduler import TournamentScheduler, generate_round_robin_matches

# This is what the LLM would extract from the natural language input:
# "We are traveling from Oakland, and my assistant leaves at 3 PM Sunday"

def extract_from_natural_language(text: str) -> dict:
    """
    Simulated LLM extraction - in production this would call an LLM API
    """
    # Example: LLM parses the input into this structured format
    return {
        "metadata": {
            "version": "1.0",
            "source_text": text,
            "parser_confidence": 0.92,
            "clarification_needed": ["tournament.dates", "team.name"]
        },
        "tournament": {
            "name": "Regional Tournament",
            "sport": "basketball",
            "start_date": "2024-07-20",
            "end_date": "2024-07-21",
            "time_zone": "America/Los_Angeles",
            "duration_per_match": 90,
            "break_between_matches": 30
        },
        "teams": [
            {
                "id": "oakland_team",
                "name": "Oakland Eagles",
                "travel_origin": "Oakland, CA",
                "coach_ids": ["head_coach_1", "assistant_1"],
                "preferences": {
                    "avoid_times": [
                        {
                            "day_of_week": "sunday",
                            "start_time": "15:00",
                            "end_time": "20:00"  # Assistant leaves at 3 PM Sunday
                        }
                    ]
                }
            }
        ],
        "venues": [
            {
                "id": "main_venue",
                "name": "Central Sports Complex",
                "capacity": 500,
                "location": {
                    "address": "123 Main St, San Francisco, CA"
                },
                "available_times": [
                    {"day_of_week": "saturday", "start_time": "08:00", "end_time": "20:00"},
                    {"day_of_week": "sunday", "start_time": "08:00", "end_time": "18:00"}
                ]
            }
        ],
        "people": [
            {
                "id": "assistant_1",
                "name": "Assistant Coach Smith",
                "role": "assistant_coach",
                "availability": [
                    {"day_of_week": "sunday", "start_time": "08:00", "end_time": "15:00"}
                ]
            }
        ],
        "constraints": {
            "hard": {
                "min_rest_hours": 8,  # Default minimum rest between matches
                "back_to_back_limit": 2
            },
            "soft": {
                "prefer_local_matchups": True,
                "prime_time_preference_weight": 5
            }
        }
    }


def run_example():
    """Run the complete scheduling pipeline"""
    
    # Step 1: Natural language input
    natural_input = "We are traveling from Oakland, and my assistant leaves at 3 PM Sunday"
    print("=" * 60)
    print("INPUT (Natural Language):")
    print(f"  '{natural_input}'")
    print()
    
    # Step 2: LLM extraction
    tournament_spec = extract_from_natural_language(natural_input)
    print("=" * 60)
    print("STEP 1: LLM Constraint Extraction")
    print(f"  Confidence: {tournament_spec['metadata']['parser_confidence']:.0%}")
    print(f"  Clarification needed: {tournament_spec['metadata']['clarification_needed']}")
    print()
    
    # Step 3: Build additional teams from example (would come from LLM in full system)
    # For demo, we add more teams
    tournament_spec["teams"].extend([
        {"id": "sf_team", "name": "SF Tigers", "home_venue_id": "main_venue"},
        {"id": "la_team", "name": "LA Wolves", "home_venue_id": "main_venue"},
        {"id": "sd_team", "name": "SD Sharks", "home_venue_id": "main_venue"}
    ])
    
    # Step 4: Generate all matches
    team_ids = [t['id'] for t in tournament_spec['teams']]
    matches = generate_round_robin_matches(team_ids)
    print("=" * 60)
    print(f"STEP 2: Match Generation ({len(matches)} total matches)")
    for m in matches:
        print(f"  Match {m['id']}: {m['team_a']} vs {m['team_b']}")
    print()
    
    # Step 5: Run OR-Tools solver
    scheduler = TournamentScheduler(tournament_spec)
    result = scheduler.solve(matches)
    
    print("=" * 60)
    print("STEP 3: OR-Tools Optimization")
    print(f"  Status: {result['status']}")
    
    if result['status'] == 'success':
        print()
        print("SCHEDULED MATCHES:")
        for match in result['matches']:
            start = match['start_time'].split('T')[1][:5]  # Extract HH:MM
            date = match['start_time'].split('T')[0]
            print(f"  {date} {start} - {match['team_a']} vs {match['team_b']} @ {match['venue_id']}")
    
    print()
    print("=" * 60)
    print("ARCHITECTURE SUMMARY:")
    print("  1. LLM Parser extracts constraints → JSON")
    print("  2. JSON validates against schema")
    print("  3. OR-Tools CP-SAT builds constraint model")
    print("  4. Solver finds optimal schedule")
    print("  5. Output: conflict-free match times & venues")


if __name__ == "__main__":
    run_example()