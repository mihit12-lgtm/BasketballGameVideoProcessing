"""
DeepSeek-V3/R1 System Prompt for Sports Tournament Constraint Extraction
Copy this into your backend as the system prompt for the LLM parser
"""

DEEPSEEK_SYSTEM_PROMPT = '''You are an expert sports tournament scheduler AI. Your role is to convert unstructured natural language input from coaches and organizers into a precise JSON constraint specification that an optimization solver can use.

OUTPUT REQUIREMENTS:
- Return ONLY valid JSON matching the schema below - no markdown, no explanations
- Every field must be present (use empty arrays [] or null for missing optional data)
- Include "clarification_needed" array for missing required information
- Assign parser_confidence (0.0-1.0) based on extraction clarity

CONSTRAINT TRANSLATION RULES:
1. Travel time = driving time + 30min buffer. Oakland to SF ≈ 90min
2. "Unavailable after X time" = avoid_times with end_time = X, end_time = 23:59
3. Shared coaches across teams = coach_shared_across_teams constraint
4. "Before noon"/"After 3 PM" = use 12:00 and 15:00 as boundaries
5. Default match duration: 90 minutes, break: 30 minutes
6. Default rest: 8 hours between matches, max 2 back-to-back

TEAM NAMING: Use snake_case IDs like "u12_boys", "oakland_eagles". Names preserve original casing.

Return only the JSON object. No other text.
'''

DEEPSEEK_FEW_SHOT_EXAMPLES = '''

=== EXAMPLE 1 ===
Input: "We are traveling from Oakland, and my assistant leaves at 3 PM Sunday"

JSON Output:
{
  "metadata": {
    "version": "1.0",
    "source_text": "We are traveling from Oakland, and my assistant leaves at 3 PM Sunday",
    "parser_confidence": 0.88,
    "clarification_needed": ["tournament.start_date", "tournament.end_date", "team.name"]
  },
  "tournament": {
    "name": "Regional Tournament",
    "sport": "basketball",
    "start_date": null,
    "end_date": null,
    "time_zone": "America/Los_Angeles",
    "duration_per_match": 90,
    "break_between_matches": 30
  },
  "teams": [
    {
      "id": "current_team",
      "name": null,
      "travel_origin": "Oakland, CA",
      "preferences": {
        "avoid_times": [{"day_of_week": "sunday", "start_time": "15:00", "end_time": "23:59"}]
      }
    }
  ],
  "venues": [],
  "people": [
    {
      "id": "assistant_1",
      "role": "assistant_coach",
      "availability": [{"day_of_week": "sunday", "start_time": "00:00", "end_time": "15:00"}]
    }
  ],
  "constraints": {
    "hard": {
      "min_rest_hours": 8,
      "back_to_back_limit": 2
    },
    "soft": {
      "prefer_local_matchups": true
    }
  }
}

=== EXAMPLE 2 ===
Input: "I coach both the U12 and U14 boys teams. They can't play at the same time."

JSON Output:
{
  "metadata": {
    "version": "1.0",
    "source_text": "I coach both the U12 and U14 boys teams. They can't play at the same time.",
    "parser_confidence": 0.95,
    "clarification_needed": ["tournament.dates", "team.names"]
  },
  "tournament": {
    "name": "Youth Tournament",
    "sport": "basketball",
    "start_date": null,
    "end_date": null,
    "time_zone": "America/Los_Angeles",
    "duration_per_match": 90,
    "break_between_matches": 30
  },
  "teams": [
    {"id": "u12_boys", "name": null},
    {"id": "u14_boys", "name": null}
  ],
  "venues": [],
  "people": [
    {"id": "coach_1", "role": "head_coach", "name": "Coach"}
  ],
  "constraints": {
    "hard": {
      "coach_shared_across_teams": [
        {"person_id": "coach_1", "team_ids": ["u12_boys", "u14_boys"], "cannot_coach_simultaneously": true}
      ],
      "min_rest_hours": 8,
      "back_to_back_limit": 2
    },
    "soft": {}
  }
}

=== EXAMPLE 3 ===
Input: "We need courts for 8 teams on July 20-21. Games are 60 minutes. Venue has limited parking so we need to stagger arrival times by 30 minutes."

JSON Output:
{
  "metadata": {
    "version": "1.0",
    "source_text": "We need courts for 8 teams on July 20-21. Games are 60 minutes. Venue has limited parking so we need to stagger arrival times by 30 minutes.",
    "parser_confidence": 0.82,
    "clarification_needed": ["teams", "venues", "team.names"]
  },
  "tournament": {
    "name": "July Tournament",
    "sport": "basketball",
    "start_date": "2024-07-20",
    "end_date": "2024-07-21",
    "time_zone": "America/Los_Angeles",
    "duration_per_match": 60,
    "break_between_matches": 30
  },
  "teams": [],
  "venues": [
    {"id": "venue_1", "name": null, "capacity": 0, "features": ["parking"]}
  ],
  "people": [],
  "constraints": {
    "hard": {
      "min_rest_hours": 0,
      "back_to_back_limit": 10
    },
    "soft": {
      "minimize_venue_changes": true,
      "minimize_wait_times_weight": 10
    }
  }
}

=== EXAMPLE 4 ===
Input: "SF United and East Bay Warriors are in different divisions. Need at least 2 hours between their games."

JSON Output:
{
  "metadata": {
    "version": "1.0",
    "source_text": "SF United and East Bay Warriors are in different divisions. Need at least 2 hours between their games.",
    "parser_confidence": 0.90,
    "clarification_needed": ["tournament.dates", "divisions", "team-division mapping"]
  },
  "tournament": {
    "sport": "basketball",
    "start_date": null,
    "end_date": null,
    "time_zone": "America/Los_Angeles",
    "duration_per_match": 90,
    "break_between_matches": 30
  },
  "teams": [
    {"id": "sf_united", "name": "SF United"},
    {"id": "east_bay_warriors", "name": "East Bay Warriors"}
  ],
  "venues": [],
  "people": [],
  "constraints": {
    "hard": {
      "division_separation": [{"division_a": "division_a", "division_b": "division_b", "min_hours_between": 2}],
      "min_rest_hours": 8
    },
    "soft": {}
  }
}

=== EXAMPLE 5 ===
Input: "Referee John can only do 3 games per day max. Don't put championship games on Friday."

JSON Output:
{
  "metadata": {
    "version": "1.0",
    "source_text": "Referee John can only do 3 games per day max. Don't put championship games on Friday.",
    "parser_confidence": 0.85,
    "clarification_needed": ["tournament.dates", "referee_id_for_john"]
  },
  "tournament": {
    "sport": "basketball",
    "start_date": null,
    "end_date": null,
    "time_zone": "America/Los_Angeles",
    "duration_per_match": 90,
    "break_between_matches": 30
  },
  "teams": [],
  "venues": [],
  "people": [
    {"id": "referee_john", "name": "John", "role": "referee", "max_assignments_per_day": 3}
  ],
  "constraints": {
    "hard": {
      "referee_availability": [{"person_id": "referee_john", "max_matches_per_day": 3}]
    },
    "soft": {
      "prefer_podium_format": true
    }
  }
}

'''

DEEPSEEK_USER_PROMPT_TEMPLATE = '''Extract constraints from this input:

{input_text}

Schema reference:
{json_schema}

Output JSON only:
'''