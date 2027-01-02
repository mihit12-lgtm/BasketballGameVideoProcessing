"""
LLM Prompt Templates for Sports Tournament Constraint Extraction
These prompts are designed for use with any LLM API (OpenAI, Anthropic, Google, etc.)
"""

# System prompt for constraint extraction
SYSTEM_PROMPT = """You are an expert scheduler for sports tournaments. Your job is to extract structured scheduling constraints from natural language input provided by coaches or tournament organizers.

OUTPUT REQUIREMENTS:
1. Return ONLY valid JSON that conforms to the provided schema
2. Be concise but complete - include every constraint mentioned
3. If information is ambiguous or missing, add it to the "clarification_needed" array
4. Assign confidence scores (0.0-1.0) to your extractions

ENTITY RECOGNITION GUIDE:
- Team names: Often include city/school names (e.g., "Oakland Eagles", "SF Tigers")
- Travel origins: Cities, addresses, or venue names ("from Oakland", "traveling from Reno")
- Time references: Days, times, durations ("Sunday 3 PM", "Saturday morning", "90 minutes")
- Person roles: head coach, assistant coach, coach, referee, umpire
- Venue features: court, field, arena, indoor, outdoor, parking

CONSTRAINT EXTRACTION PRIORITIES:
1. Time blocks (availability, avoid times)
2. Travel constraints (distance, departure times)
3. Shared resources (coaches, referees across teams)
4. Venue constraints (capacity, features, availability)
5. Tournament structure (dates, match duration)

Return JSON only, no markdown formatting.
"""

# User prompt template
USER_PROMPT_TEMPLATE = """Extract all tournament constraints from this input:

INPUT: "{input_text}"

SCHEMA:
{json_schema}

OUTPUT FORMAT - Return a single JSON object:
{{
  "metadata": {{
    "version": "1.0",
    "source_text": "{input_text}",
    "parser_confidence": 0.0,
    "clarification_needed": []
  }},
  "tournament": {{
    "name": "string",
    "sport": "basketball|soccer|volleyball|hockey|baseball|tennis|custom",
    "start_date": "YYYY-MM-DD",
    "end_date": "YYYY-MM-DD", 
    "time_zone": "America/Los_Angeles",
    "duration_per_match": 90,
    "break_between_matches": 30
  }},
  "teams": [
    {{
      "id": "unique_identifier",
      "name": "Team Name",
      "home_venue_id": "optional_venue_ref",
      "division": "optional_division_name",
      "coach_ids": ["person_id_1", "person_id_2"],
      "player_count": 12,
      "travel_origin": "city_or_address",
      "preferences": {{
        "preferred_times": [{{"day_of_week": "saturday", "start_time": "09:00", "end_time": "17:00"}}],
        "avoid_times": [{{"day_of_week": "sunday", "start_time": "15:00", "end_time": "18:00"}}],
        "seed": 1
      }}
    }}
  ],
  "venues": [
    {{
      "id": "unique_identifier",
      "name": "Venue Name",
      "location": {{"address": "...", "coordinates": {{"lat": 0.0, "lng": 0.0}}}},
      "capacity": 500,
      "available_times": [{{"day_of_week": "saturday", "start_time": "08:00", "end_time": "20:00"}}],
      "features": ["indoor", "parking"]
    }}
  ],
  "people": [
    {{
      "id": "unique_identifier",
      "name": "Person Name",
      "role": "head_coach|assistant_coach|referee|organizer",
      "availability": [{{"day_of_week": "sunday", "start_time": "15:00", "end_time": "18:00"}}],
      "max_assignments_per_day": 4
    }}
  ],
  "constraints": {{
    "hard": {{
      "back_to_back_limit": 2,
      "min_rest_hours": 8,
      "max_travel_distance_hours": 3,
      "venue_capacity_requirement": true,
      "max_matches_per_venue_per_day": 8
    }},
    "soft": {{
      "prefer_local_matchups": true,
      "prime_time_preference_weight": 5
    }}
  }}
}}
}}

If any required fields cannot be determined, list them in "clarification_needed" like ["tournament.start_date", "venue.location"].
"""

# Few-shot examples for the LLM
EXAMPLES = [
    {
        "input": "We have 8 teams playing Saturday and Sunday, July 20-21. Team Thunder travels from Oakland and prefers not to play Sunday afternoon.",
        "output": {
            "metadata": {
                "version": "1.0",
                "source_text": "We have 8 teams playing Saturday and Sunday, July 20-21. Team Thunder travels from Oakland and prefers not to play Sunday afternoon.",
                "parser_confidence": 0.75,
                "clarification_needed": ["teams", "venues"]
            },
            "tournament": {
                "name": "Thunder Tournament",
                "sport": "basketball",
                "start_date": "2024-07-20",
                "end_date": "2024-07-21",
                "time_zone": "America/Los_Angeles",
                "duration_per_match": 90,
                "break_between_matches": 30
            },
            "teams": [
                {
                    "id": "thunder",
                    "name": "Thunder",
                    "travel_origin": "Oakland",
                    "preferences": {
                        "avoid_times": [{"day_of_week": "sunday", "start_time": "12:00", "end_time": "17:00"}]
                    }
                }
            ],
            "venues": [],
            "people": [],
            "constraints": {
                "hard": {},
                "soft": {}
            }
        }
    },
    {
        "input": "My assistant coach leaves at 3 PM Sunday, so we can't play after that. We're traveling from Oakland.",
        "output": {
            "metadata": {
                "version": "1.0",
                "source_text": "My assistant coach leaves at 3 PM Sunday, so we can't play after that. We're traveling from Oakland.",
                "parser_confidence": 0.9,
                "clarification_needed": ["teams", "venues", "tournament_dates"]
            },
            "tournament": {
                "sport": "basketball",
                "duration_per_match": 90
            },
            "teams": [
                {
                    "id": "current_team",
                    "name": "Current Team",
                    "travel_origin": "Oakland"
                }
            ],
            "venues": [],
            "people": [
                {
                    "id": "assistant_coach_1",
                    "name": "Assistant Coach",
                    "role": "assistant_coach",
                    "availability": [{"day_of_week": "sunday", "start_time": "08:00", "end_time": "15:00"}]
                }
            ],
            "constraints": {
                "hard": {},
                "soft": {}
            }
        }
    }
]

# Prompt for disambiguation when fields are missing
CLARIFICATION_PROMPT = """
The previous extraction is missing required information. Generate clarification questions for:

MISSING_FIELDS: {missing_fields}

Ask the user specific questions to obtain the missing information. Be concise and direct.
"""

# Prompt for handling conflicts
CONFLICT_ANALYSIS_PROMPT = """
The extracted constraints have potential conflicts. Analyze:

CONFLICTS: {conflicts}

Suggest resolutions or ask clarifying questions. Return either a resolved constraint set or questions.
"""