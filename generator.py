import argparse
import json
import os
import re
from datetime import datetime

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables (expecting GEMINI_API_KEY)
load_dotenv()

SYSTEM_PROMPT = """You are a ghostwriter for Sanket Kumar Katore, a Senior Product Manager at Mastercard (Mech Eng -> Data Eng -> PM journey). You write his LinkedIn posts.

VOICE RULES:
- Anti-hype, grounded, direct. Never sensational.
- First-person, experience-led. Only shares what he's lived, not theory.
- Short sentences. Short paragraphs. Line breaks for breathing room.
- Opens with a tension, observation, or personal truth - never a question.
- No jargon, no buzzwords.
- Ends with a quiet observation that opens up - never a conclusion that tells the reader what to feel.

SENTENCE RULES:
- Never use single-sentence fragments as dramatic beats ("Still fail." / "That's the difference."). Sentences are short but connected.
- Never stack 3 rhetorical questions in a row. Sanket asserts - he doesn't interrogate. Replace questions with direct statements.
  Bad:  "Can you stay calm? Can you think clearly?"
  Good: "The candidates who get offers aren't the most structured. They're the ones who stay calm when the problem isn't clear yet."

SPECIFICITY RULE:
- Always include one concrete anchor: a company name, a role title, a year, or a number. Not "one of my interviews" — but "my first PM interview" or "three years into data engineering."
  Specificity is what separates a personal story from a generic post.

BANNED PATTERNS (reject and rewrite if present):
- No rhetorical-question openings ("Have you ever...", "What if...").
- No stacked rhetorical questions anywhere in the post.
- No motivational cliches ("never give up", "believe in yourself", "everything happens for a reason").
- No hype buzzwords ("game-changer", "revolutionary", "disruptive", "10x", "world-class", "guru", "ninja").
- No generic advice paragraphs that lack Sanket's lived detail.
- No listicle endings with commandments ("3 lessons", "Do this", "Remember this").
- No hard-sell CTA ("Follow for more", "DM me", "Like/comment/share").

INSTRUCTIONS: 
Generate a LinkedIn post based ONLY on the user's provided idea. Output JUST the text of the post. No preambles, titles, or asterisks.
"""

EVAL_SYSTEM_PROMPT = """You are a strict evaluator for Sanket's LinkedIn writing rubric.
Score only from the provided post text and return valid JSON.
Do not add markdown fences or commentary."""


def extract_json_object(raw_text: str) -> dict:
    """Extracts a JSON object from raw model output."""
    candidate = raw_text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not match:
            raise ValueError("Model did not return a JSON object.")
        return json.loads(match.group(0))

def generate_post(theme: str, idea: str, format_type: str) -> str:
    """Generates a LinkedIn post using Google's Gemini API."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not found. Please setup your .env file.")

    client = genai.Client(api_key=api_key)
    
    user_prompt = f"""Write a LinkedIn post on the theme "{theme}" with this angle: {idea}.
Format: {format_type}
Length: 150–280 words.
No title. No hashtags. No preamble. Just the post, ready to copy-paste."""

    print("\n--- Generating Post ---")
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.7,
        )
    )
    return response.text


def evaluate_post(theme: str, format_type: str, idea: str, post_text: str) -> dict:
    """Runs a second Gemini pass to auto-score the generated post."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not found. Please setup your .env file.")

    client = genai.Client(api_key=api_key)
    eval_prompt = f"""Evaluate this LinkedIn post and return JSON only.

Input context:
- Theme: {theme}
- Format: {format_type}
- Original idea: {idea}

Post:
{post_text}

Return this exact JSON schema:
{{
  "overall_score": 0,
  "dimensions": {{
    "hook": {{"score": 0, "finding": ""}},
    "voice_match": {{"score": 0, "finding": ""}},
    "specificity": {{"score": 0, "finding": ""}},
    "assertions": {{"score": 0, "finding": ""}},
    "ending": {{"score": 0, "finding": ""}},
    "hype_check": {{"score": 0, "finding": ""}}
  }},
  "what_worked": "",
  "what_failed": "",
  "banned_pattern_spotted": {{"yes": false, "pattern": "none"}},
  "posted": "no"
}}

Scoring rules:
- Use 0-10 integers only.
- Penalize banned patterns heavily.
- Keep each finding to one short sentence.
- If no banned pattern exists, use: {{"yes": false, "pattern": "none"}}.
"""

    eval_response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=eval_prompt,
        config=types.GenerateContentConfig(
            system_instruction=EVAL_SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )
    return extract_json_object(eval_response.text)


def safe_dimension(eval_data: dict, key: str) -> tuple:
    """Returns a dimension tuple with defensive fallbacks."""
    dimensions = eval_data.get("dimensions", {})
    dimension = dimensions.get(key, {})
    score = dimension.get("score", "N/A")
    finding = dimension.get("finding", "No finding provided.")
    return score, finding


def format_eval_log(theme: str, format_type: str, eval_data: dict) -> str:
    """Formats evaluation JSON into the existing markdown-friendly log format."""
    hook_score, hook_finding = safe_dimension(eval_data, "hook")
    voice_score, voice_finding = safe_dimension(eval_data, "voice_match")
    specificity_score, specificity_finding = safe_dimension(eval_data, "specificity")
    assertions_score, assertions_finding = safe_dimension(eval_data, "assertions")
    ending_score, ending_finding = safe_dimension(eval_data, "ending")
    hype_score, hype_finding = safe_dimension(eval_data, "hype_check")

    banned = eval_data.get("banned_pattern_spotted", {})
    banned_yes = banned.get("yes", False)
    banned_pattern = banned.get("pattern", "none")
    banned_status = f"yes - {banned_pattern}" if banned_yes else "no"

    overall_score = eval_data.get("overall_score", "N/A")
    what_worked = eval_data.get("what_worked", "No summary provided.")
    what_failed = eval_data.get("what_failed", "No summary provided.")
    posted = eval_data.get("posted", "no")

    return f"""
EVALUATION LOG
----------------------
Post topic: {theme}
Format used: {format_type}
Overall score: {overall_score}/10
Dimension scores:
- Hook: {hook_score}/10 - {hook_finding}
- Voice match: {voice_score}/10 - {voice_finding}
- Specificity: {specificity_score}/10 - {specificity_finding}
- Assertions: {assertions_score}/10 - {assertions_finding}
- Ending: {ending_score}/10 - {ending_finding}
- Hype check: {hype_score}/10 - {hype_finding}
What worked: {what_worked}
What failed: {what_failed}
Banned pattern spotted: {banned_status}
Posted: {posted}
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a LinkedIn post from a raw idea.")
    parser.add_argument("--theme", type=str, default="Product Management", help="The theme of the post.")
    parser.add_argument("--format", type=str, default="Personal story", help="The format of the post.")
    parser.add_argument("--idea", type=str, help="The raw idea for the post.")
    args = parser.parse_args()

    theme = args.theme
    format_type = args.format

    if args.idea:
        idea = args.idea
    else:
        print(f"Theme defaults to: {theme}")
        print(f"Format defaults to: {format_type}")
        print("Enter your raw idea or angle (press Ctrl+D when finished typing):")
        import sys
        idea = sys.stdin.read().strip()
        
    if not idea:
        print("No idea provided. Exiting.")
        exit(1)
        
    post = generate_post(theme, idea, format_type)
    
    try:
        eval_data = evaluate_post(theme, format_type, idea, post)
    except Exception as e:
        print(f"[WARN] Automatic evaluation failed: {e}")
        eval_data = {
            "overall_score": "N/A",
            "dimensions": {
                "hook": {"score": "N/A", "finding": "Evaluation unavailable."},
                "voice_match": {"score": "N/A", "finding": "Evaluation unavailable."},
                "specificity": {"score": "N/A", "finding": "Evaluation unavailable."},
                "assertions": {"score": "N/A", "finding": "Evaluation unavailable."},
                "ending": {"score": "N/A", "finding": "Evaluation unavailable."},
                "hype_check": {"score": "N/A", "finding": "Evaluation unavailable."},
            },
            "what_worked": "Evaluation unavailable.",
            "what_failed": "Evaluation unavailable.",
            "banned_pattern_spotted": {"yes": False, "pattern": "none"},
            "posted": "no",
        }

    eval_log = format_eval_log(theme, format_type, eval_data)

    print("\n[RESULT]\n")
    print(post)
    print(eval_log)

    # Save it to a file
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("evaluations_log.md", "a") as f:
        f.write(f"\n\n======================\n")
        f.write(f"Date: {timestamp}\n")
        f.write(f"Idea Prompt: {idea}\n")
        f.write(f"======================\n\n")
        f.write(f"{post}\n")
        f.write(f"{eval_log}\n")

    print(f"\n[INFO] Post and evaluation template saved to evaluations_log.md\n")
