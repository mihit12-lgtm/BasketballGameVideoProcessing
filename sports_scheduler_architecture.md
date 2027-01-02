# Hybrid AI-Powered Sports Scheduling System Architecture

## Executive Summary

This document outlines a robust architecture for a hybrid sports scheduling system that combines natural language processing (LLM) with constraint programming (Google OR-Tools CP-SAT) to generate conflict-free tournament schedules from unstructured coach input.

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    USER INPUT (Natural Language)                  │
│  "We travel from Oakland, assistant leaves at 3 PM Sunday..."    │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│            LLM PARSER & CONSTRAINT EXTRACTOR (AI Layer)         │
│  • Extracts entities and relationships                           │
│  • Validates against schema                                      │
│  • Handles ambiguity and clarification                            │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│              CONSTRAINT JSON (Structured Schema)                  │
│  • Strict, versioned schema                                      │
│  • Extensible for new constraint types                           │
│  • Complete tournament specification                             │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│           OR-TOOLS CP-SAT SOLVER (Optimization Layer)           │
│  • Constraint satisfaction problem solver                         │
│  • Handles hard constraints (travel, availability)              │
│  • Applies soft constraints (preferences, fairness)               │
│  • Optimizes objective function (minimize conflicts)              │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                  SCHEDULE OUTPUT (JSON + Display)                 │
│  • Conflict-free matchups                                        │
│  • Visualizable timeline                                         │
│  • Constraint violation reports                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Core JSON Schema (v1.0)

### Tournament Schema Structure

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "$id": "https://sports-scheduler.ai/schemas/tournament/v1.0",
  "title": "Sports Tournament Constraint Specification",
  "type": "object",
  "required": ["tournament", "teams", "venues", "constraints"],
  "properties": {
    "metadata": {
      "type": "object",
      "properties": {
        "version": { "type": "string", "const": "1.0" },
        "generated_at": { "type": "string", "format": "date-time" },
        "source_text": { "type": "string" },
        "parser_confidence": { "type": "number", "minimum": 0, "maximum": 1 }
      }
    },
    
    "tournament": {
      "type": "object",
      "required": ["name", "sport", "start_date", "end_date", "time_zone"],
      "properties": {
        "name": { "type": "string" },
        "sport": { "type": "string", "enum": ["basketball", "soccer", "volleyball", "hockey", "baseball", "tennis"] },
        "start_date": { "type": "string", "format": "date" },
        "end_date": { "type": "string", "format": "date" },
        "time_zone": { "type": "string" },
        "duration_per_match": { "type": "integer", "minimum": 1, "description": "Minutes" },
        "break_between_matches": { "type": "integer", "minimum": 0, "description": "Minutes" }
      }
    },

    "teams": {
      "type": "array",
      "items": {
        "$ref": "#/definitions/team"
      }
    },

    "venues": {
      "type": "array",
      "items": {
        "$ref": "#/definitions/venue"
      }
    },

    "constraints": {
      "$ref": "#/definitions/constraints"
    }
  },

  "definitions": {
    "team": {
      "type": "object",
      "required": ["id", "name", "home_venue_id"],
      "properties": {
        "id": { "type": "string", "pattern": "^[a-zA-Z0-9_-]+$" },
        "name": { "type": "string" },
        "home_venue_id": { "type": "string" },
        "division": { "type": "string" },
        "coach_ids": { 
          "type": "array", 
          "items": { "type": "string" },
          "description": "Can have multiple coaches (head coach, assistant, etc)"
        },
        "player_count": { "type": "integer", "minimum": 1 },
        "travel_origin": { 
          "type": "string",
          "description": "Geographic location, address, or venue_id for travel calculations"
        },
        "preferences": {
          "type": "object",
          "properties": {
            "preferred_times": {
              "type": "array",
              "items": { "$ref": "#/definitions/time_block" }
            },
            "avoid_times": {
              "type": "array",
              "items": { "$ref": "#/definitions/time_block" }
            },
            "preferred_venues": {
              "type": "array",
              "items": { "type": "string" }
            },
            "seed": { "type": "integer", "minimum": 1 }
          }
        }
      }
    },

    "venue": {
      "type": "object",
      "required": ["id", "name", "location", "capacity"],
      "properties": {
        "id": { "type": "string", "pattern": "^[a-zA-Z0-9_-]+$" },
        "name": { "type": "string" },
        "location": { 
          "type": "object",
          "properties": {
            "address": { "type": "string" },
            "coordinates": {
              "type": "object",
              "properties": {
                "lat": { "type": "number" },
                "lng": { "type": "number" }
              }
            },
            "timezone": { "type": "string" }
          }
        },
        "capacity": { "type": "integer", "minimum": 1 },
        "available_times": {
          "type": "array",
          "items": { "$ref": "#/definitions/time_block" }
        },
        "features": {
          "type": "array",
          "items": { "type": "string", "enum": ["indoor", "outdoor", "lighting", "parking", "locker_rooms"] }
        },
        "travel_time_from": {
          "type": "object",
          "additionalProperties": { 
            "type": "object",
            "properties": {
              "minutes": { "type": "integer" },
              "traffic_factor": { "type": "number", "default": 1.0 }
            }
          },
          "description": "Travel time cache to other venues/locations"
        }
      }
    },

    "person": {
      "type": "object",
      "required": ["id", "name", "role"],
      "properties": {
        "id": { "type": "string" },
        "name": { "type": "string" },
        "role": { "type": "string", "enum": ["head_coach", "assistant_coach", "referee", "organizer"] },
        "availability": {
          "type": "array",
          "items": { "$ref": "#/definitions/time_block" }
        },
        "qualifications": {
          "type": "array",
          "items": { "type": "string" }
        }
      }
    },

    "time_block": {
      "type": "object",
      "required": ["day_of_week", "start_time", "end_time"],
      "properties": {
        "day_of_week": { "type": "string", "enum": ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"] },
        "start_time": { "type": "string", "pattern": "^([0-1]?[0-9]|2[0-3]):[0-5][0-9]$" },
        "end_time": { "type": "string", "pattern": "^([0-1]?[0-9]|2[0-3]):[0-5][0-9]$" },
        "date": { "type": "string", "format": "date", "description": "Optional specific date (overrides day_of_week)" }
      }
    },

    "constraints": {
      "type": "object",
      "properties": {
        "hard": { "$ref": "#/definitions/hard_constraints" },
        "soft": { "$ref": "#/definitions/soft_constraints" }
      }
    },

    "hard_constraints": {
      "type": "object",
      "properties": {
        "back_to_back_limit": { "type": "integer", "minimum": 0, "description": "Max consecutive matches per team" },
        "max_travel_distance_hours": { "type": "number", "minimum": 0 },
        "min_rest_hours": { "type": "number", "minimum": 0 },
        "division_separation": { 
          "type": "array",
          "items": {
            "type": "object",
            "required": ["division_a", "division_b"],
            "properties": {
              "division_a": { "type": "string" },
              "division_b": { "type": "string" },
              "min_hours_between": { "type": "number", "minimum": 0 }
            }
          }
        },
        "referee_availability": {
          "type": "array",
          "items": { "$ref": "#/definitions/referee_constraint" }
        },
        
        "coach_shared_across_teams": {
          "type": "array",
          "items": { "$ref": "#/definitions/shared_coach_constraint" }
        },
        
        "venue_capacity_requirement": {
          "type": "boolean",
          "default": true
        },
        
        "max_matches_per_venue_per_day": {
          "type": "integer",
          "minimum": 1
        }
      }
    },

    "soft_constraints": {
      "type": "object",
      "properties": {
        "prefer_local_matchups": { "type": "boolean", "default": true },
        "prefer_podium_format": { "type": "boolean" },
        "minimize_venue_changes": { "type": "boolean", "default": true },
        "seed_based_pairings": { "type": "boolean", "default": false },
        "fair_referee_distribution": { "type": "boolean", "default": true },
        "prime_time_preference_weight": { "type": "number", "minimum": 0, "maximum": 10 }
      }
    },

    "referee_constraint": {
      "type": "object",
      "required": ["referee_id", "max_matches_per_day"],
      "properties": {
        "referee_id": { "type": "string" },
        "max_matches_per_day": { "type": "integer", "minimum": 1 },
        "preferred_divisions": {
          "type": "array",
          "items": { "type": "string" }
        },
        "qualified_matchups": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["team_a_id", "team_b_id", "qualified"],
            "properties": {
              "team_a_id": { "type": "string" },
              "team_b_id": { "type": "string" },
              "qualified": { "type": "boolean" }
            }
          }
        }
      }
    },

    "shared_coach_constraint": {
      "type": "object",
      "required": ["coach_id", "team_ids"],
      "properties": {
        "coach_id": { "type": "string" },
        "team_ids": {
          "type": "array",
          "items": { "type": "string" },
          "minItems": 2
        },
        "cannot_coach_simultaneously": { "type": "boolean", "default": true },
        "max_travel_between_matches_hours": { "type": "number" }
      }
    }
  }
}
```

---

## Example: Parsing "We are traveling from Oakland, and my assistant leaves at 3 PM Sunday"

### Input Transformation

**Natural Language Input:**
```
"We are traveling from Oakland, and my assistant leaves at 3 PM Sunday"
```

**JSON Output:**
```json
{
  "tournament": {
    "name": "Summer Tournament",
    "sport": "basketball",
    "start_date": "2024-07-20",
    "end_date": "2024-07-22",
    "time_zone": "America/Los_Angeles",
    "duration_per_match": 90,
    "break_between_matches": 30
  },
  "teams": [
    {
      "id": "team_a",
      "name": "Unknown Team",
      "home_venue_id": null,
      "coach_ids": ["coach_main", "assistant_coach_1"],
      "travel_origin": "Oakland, CA",
      "preferences": {
        "avoid_times": [
          {
            "day_of_week": "sunday",
            "start_time": "15:00",
            "end_time": "18:00"
          }
        ]
      }
    }
  ],
  "constraints": {
    "hard": {
      "min_rest_hours": 12
    }
  }
}
```

---

## Enhanced Schema Features

### 1. Travel System

The schema supports multiple travel constraint representations:

```json
{
  "travel_matrix": {
    "team_a": {
      "venue_home_court": 0,
      "venue_visitor_center": 120,
      "venue_downtown_arena": 90
    },
    "venue_home_court": {
      "venue_visitor_center": 45,
      "venue_downtown_arena": 30
    }
  },
  "travel_speed_assumption": {
    "avg_mph": 45,
    "traffic_multiplier": 1.3
  }
}
```

### 2. Flexible Time Blocks

Supports both recurring and specific time constraints:

```json
{
  "available_times": [
    { "day_of_week": "saturday", "start_time": "08:00", "end_time": "20:00" },
    { "day_of_week": "sunday", "start_time": "08:00", "end_time": "18:00" },
    { "date": "2024-07-21", "start_time": "09:00", "end_time": "17:00" }
  ]
}
```

### 3. Multi-tier Constraint System

- **Hard Constraints**: Must be satisfied (impossible to schedule if violated)
- **Soft Constraints**: Weighted preferences (violated at a cost)
- **Conditional Constraints**: Only apply under certain conditions

---

## System Components

### 1. LLM Parser Module

```python
# llm_parser.py
class ConstraintExtractor:
    def __init__(self):
        self.schema_validator = JSONSchemaValidator()
        self.entity_extractor = EntityRecognizer()
        
    def parse(self, text: str) -> TournamentSpec:
        # Extract entities with confidence scores
        entities = self.entity_extractor.extract(text)
        
        # Generate structured output
        json_spec = self._build_json(entities)
        
        # Validate against schema
        self.schema_validator.validate(json_spec)
        
        return TournamentSpec(json_spec)
```

### 2. OR-Tools Solver Module

```python
# scheduler.py
class TournamentScheduler:
    def __init__(self, tournament_spec: TournamentSpec):
        self.model = cp_model.CpModel()
        self.spec = tournament_spec
        
    def build_schedule(self) -> ScheduleResult:
        # Create variables
        match_vars = self._create_match_variables()
        time_vars = self._create_time_variables()
        venue_vars = self._create_venue_variables()
        
        # Add hard constraints
        self._add_travel_constraints(time_vars, venue_vars)
        self._add_availability_constraints(match_vars, time_vars)
        self._add_division_constraints(match_vars)
        
        # Add soft constraints with weights
        self._add_preference_constraints(match_vars, time_vars, venue_vars)
        
        # Solve
        solver = cp_model.CpSolver()
        status = solver.Solve(self.model)
        
        return self._extract_solution(solver, match_vars, time_vars, venue_vars)
```

### 3. Integration Pipeline

```python
# pipeline.py
def scheduling_pipeline(natural_language_input: str) -> ScheduleOutput:
    # Step 1: Parse with LLM
    spec = parser.parse(natural_language_input)
    
    # Step 2: Validate completeness
    missing = validator.check_required_fields(spec)
    if missing:
        clarification = llm.generate_clarification_questions(missing)
        return clarification
    
    # Step 3: Run optimization
    schedule = scheduler.build_schedule(spec)
    
    # Step 4: Format output
    return formatter.format(schedule, spec)
```

---

## Extensibility Design

### Adding New Constraint Types

The schema is designed for extension through:

1. **Additional Properties**: Schema uses `additionalProperties: true` in key areas
2. **Custom Constraint Objects**: Teams/venues can have custom constraint arrays
3. **Versioning**: Schema version enables backward compatibility

```json
{
  "custom_constraints": [
    {
      "type": "weather_sensitive",
      "applies_to": ["team_a", "team_b"],
      "parameters": {
        "outdoor_venue_preference": true,
        "weather_threshold": "0.7"
      }
    },
    {
      "type": "school_schedule_conflict",
      "team_ids": ["high_school_team_x"],
      "school_hours": { "start": "08:00", "end": "15:00" }
    }
  ]
}
```

---

## Implementation Roadmap

### Phase 1: Core Schema & Parser
- [ ] Implement base JSON schema with validation
- [ ] Build LLM prompt template for constraint extraction
- [ ] Create entity recognition for common sports terms

### Phase 2: OR-Tools Integration
- [ ] Map JSON to CP-SAT variables
- [ ] Implement hard constraint satisfaction
- [ ] Add objective function for soft constraints

### Phase 3: Advanced Features
- [ ] Travel distance calculations via API
- [ ] Conflict resolution and explanation
- [ ] Interactive clarification system

### Phase 4: Production Ready
- [ ] Schema versioning and migration
- [ ] Performance optimization for large tournaments
- [ ] REST API wrapper

---

## Key Design Decisions

1. **Separation of Concerns**: LLM handles interpretation, solver handles optimization
2. **Schema-First**: JSON schema is the contract between components
3. **Confidence Scoring**: Parser reports extraction confidence for validation
4. **Extensible by Design**: Custom constraints allow future growth
5. **Time Zone Aware**: All times include timezone for multi-location tournaments