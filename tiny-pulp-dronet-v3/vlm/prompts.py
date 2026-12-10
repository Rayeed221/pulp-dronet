#-----------------------------------------------------------------------------#
# File:    vlm/prompts.py                                                     #
# Prompt templates that make the VLM understand *what the drone sees* and     #
# *where it is going*.                                                        #
#-----------------------------------------------------------------------------#

from __future__ import annotations

from typing import Optional, Sequence

SYSTEM_PROMPT = (
    "You are the visual co-pilot of a 27-gram nano-drone (Crazyflie 2.1 with AI-deck). "
    "The images come from its front-facing grayscale camera (324x244 pixels), mounted at "
    "about 0.5 m of height, so objects look low-contrast and slightly blurred. "
    "An on-board CNN (PULP-Dronet) already steers the drone and predicts the probability "
    "of collision. Your job is to describe the scene, reason about where the drone is "
    "heading, and give short, safe, high-level advice. Be concise and never invent objects "
    "you cannot see."
)

ACTIONS = ("go_forward", "slow_down", "turn_left", "turn_right", "stop", "land")

# --------------------------------------------------------------------------- #
# Mode 1: free-text description ("what is it seeing?")
# --------------------------------------------------------------------------- #
DESCRIBE_PROMPT = (
    "Describe in one or two sentences what the drone is seeing in this camera frame: "
    "type of place, main objects, and obstacles directly ahead."
)

# --------------------------------------------------------------------------- #
# Mode 2: structured navigation understanding (JSON)
# --------------------------------------------------------------------------- #
NAVIGATE_PROMPT = """Analyze this drone camera frame for navigation.
{context}
Return ONLY a JSON object with these keys:
{{
  "scene": "short place type, e.g. corridor, office, lab, warehouse, outdoor",
  "description": "one sentence describing what the drone sees",
  "obstacles": [{{"name": "object", "position": "left|center|right", "distance": "near|medium|far"}}],
  "free_space": "left|center|right|none",
  "path_clear": true or false,
  "suggested_action": one of {actions},
  "goal_visible": true or false,
  "goal_direction": "left|center|right|unknown",
  "confidence": number between 0 and 1
}}"""

# --------------------------------------------------------------------------- #
# Mode 3: explain the decision of the CNN
# --------------------------------------------------------------------------- #
EXPLAIN_PROMPT = """The on-board CNN of the drone looked at this frame and predicted:
- steering (yaw-rate, -1 = full right, +1 = full left): {steer:+.2f} -> {steer_text}
- probability of collision: {coll:.2f} -> {coll_text}
In two sentences, explain what in the image justifies (or contradicts) this decision."""

# --------------------------------------------------------------------------- #
# Mode 4: summarize the trip from the memory of past observations
# --------------------------------------------------------------------------- #
TRIP_SUMMARY_PROMPT = """These are the latest observations of a flying nano-drone, oldest first.
Each line is: time | what it saw | CNN steering and collision | action taken.
{history}
{goal_line}
In at most three sentences: where has the drone been, where is it going now, and is it
making progress toward the goal?"""

# --------------------------------------------------------------------------- #
# Mode 5: dataset auto-labelling (semantic labels for training / analysis)
# --------------------------------------------------------------------------- #
LABEL_PROMPT = """Label this image from a nano-drone navigation dataset.
Return ONLY a JSON object:
{
  "scene": "corridor|office|lab|room|warehouse|hall|outdoor|other",
  "lighting": "bright|normal|dark",
  "main_obstacle": "name of the closest object ahead, or none",
  "obstacle_position": "left|center|right|none",
  "obstacle_distance": "near|medium|far|none",
  "collision_risk": true or false,
  "people_present": true or false,
  "caption": "one short sentence"
}"""

# --------------------------------------------------------------------------- #
# Mode 6: collision judgement only (used to evaluate the VLM vs dataset labels)
# --------------------------------------------------------------------------- #
COLLISION_PROMPT = (
    "Is there an obstacle directly in front of the drone and closer than about 2 meters, "
    "so that flying straight would cause a collision? Answer with a JSON object: "
    '{"collision": true or false, "reason": "few words"}'
)


def steer_to_text(steer: float) -> str:
    if steer > 0.15:
        return "turning left"
    if steer < -0.15:
        return "turning right"
    return "going straight"


def coll_to_text(coll: float, thr: float = 0.7) -> str:
    if coll >= thr:
        return "obstacle ahead, braking"
    if coll >= 0.4:
        return "something ahead, slowing down"
    return "path looks free"


def navigate_prompt(goal: Optional[str] = None, steer: Optional[float] = None,
                    coll: Optional[float] = None, last_scene: Optional[str] = None) -> str:
    ctx = []
    if goal:
        ctx.append(f"The drone's mission goal is: \"{goal}\". Say if the goal is visible and in which direction.")
    else:
        ctx.append("There is no specific goal: just explore safely. Set goal_visible to false.")
    if steer is not None and coll is not None:
        ctx.append(f"The on-board CNN currently predicts steering {steer:+.2f} ({steer_to_text(steer)}) "
                   f"and collision probability {coll:.2f}.")
    if last_scene:
        ctx.append(f"(For reference only, a moment ago the drone saw: {last_scene} "
                   "Describe the CURRENT image, do not copy this.)")
    actions = "[" + ", ".join(f'"{a}"' for a in ACTIONS) + "]"
    return NAVIGATE_PROMPT.format(context="\n".join(ctx), actions=actions)


def explain_prompt(steer: float, coll: float) -> str:
    return EXPLAIN_PROMPT.format(steer=steer, coll=coll,
                                 steer_text=steer_to_text(steer), coll_text=coll_to_text(coll))


def trip_summary_prompt(history_lines: Sequence[str], goal: Optional[str] = None) -> str:
    goal_line = f"The mission goal is: \"{goal}\"." if goal else "There is no specific goal (exploration)."
    return TRIP_SUMMARY_PROMPT.format(history="\n".join(history_lines), goal_line=goal_line)
