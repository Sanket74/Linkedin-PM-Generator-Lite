import argparse
import json
import os
import re
from datetime import datetime
from typing import Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

SYSTEM_PROMPT = """You are a content strategist for Sanket Kumar Katore.
Follow the user's operational instructions exactly and return valid JSON only."""

OPERATIONAL_INSTRUCTIONS = """
AUDIENCE REALITY (from analytics):
- 40% senior professionals, 31% entry level
- 16% Product Managers, 9% Software Engineers
- Top locations: Bengaluru, Delhi, Mumbai, Pune
- Industries: IT Services 27%, Software 14%, Fintech 12%

WHAT PERFORMS (from post data):
- Personal story posts: highest engagement score (34-251)
- Resource/tangible deliverable posts: highest saves (244)
- AI-topic posts: currently low engagement (9-14)
- Framework posts: medium engagement (15-28)

BRAND DIRECTION (strategic override):
- AI + PM career is the intended niche - grow this slowly
- Career transition (Eng to PM) is the core differentiation
- Do not let low AI performance eliminate AI from the mix

CONTENT MIX RULES:
- Personal story: 3x per week minimum - data-validated
- Career transition angle: must appear every week - brand pillar
- AI content: 1x per week - brand building, not performance
- Resource drop: 1x per month when a resource exists
- Never schedule a repost - analytics confirm it underperforms

TYPE B POST RULES - enforce strictly:
- Must cite a real, verifiable source (LinkedIn report, industry survey, job market data, company announcement) by sharing direct URL
- If URL not found then mark it unverified and suggest a stat-free alternative angle
- Format: [Stat or fact] + [Sanket's interpretation]
- Must be directly relevant to aspiring PMs or engineers considering PM - not general business/leadership content
- If no verified fact is available for this week's theme, skip Type B and replace with a second Type A post

Do NOT generate opinions formatted as statistics.
Do NOT cite percentages without a named source.

Add resource availability column.
Flag the two weak angles for experience extractor input before drafting:
Week 4 Angle 1 and Week 4 Angle 2.

Week 3 AI angles need a personal anchor from Sanket's actual experience:
specific tool used, specific outcome, specific time saved or wasted.

Run experience extractor questions for this week.
Replace Week 4 theme "Surviving Organisational Chaos" with
"What nobody tells you about your first PM year".
"""


def extract_json_object(raw_text: str) -> Dict:
    """Extracts a JSON object from model output, including fenced code."""
    candidate = raw_text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not match:
            raise ValueError("Model output did not include a JSON object.")
        return json.loads(match.group(0))


def process_analytics(file_path: str, top_n: int = 10) -> Tuple[str, List[Dict]]:
    """Reads analytics and returns prompt table text + structured top-post rows."""
    try:
        df = pd.read_excel(file_path, sheet_name="Content Performance")
    except Exception as e:
        raise ValueError(
            "Could not read the Excel file. "
            "Make sure it exists and has a 'Content Performance' sheet. "
            f"Error: {e}"
        )

    metrics = ["Impressions", "Reactions", "Comments", "Saves"]
    for col in metrics:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            df[col] = 0

    df["Engagement Score"] = df["Reactions"] + (3 * df["Comments"]) + (2 * df["Saves"])
    top_posts = df.sort_values(by="Engagement Score", ascending=False).head(top_n)

    formatted_posts = ["Post topic | Impressions | Reactions | Comments | Saves | Eng Score"]
    formatted_posts.append("---|---|---|---|---|---")

    top_post_records: List[Dict] = []
    for _, row in top_posts.iterrows():
        preview = str(row.get("Post Preview", "No content")).replace("\n", " ").strip()
        preview_short = f"{preview[:60]}..." if len(preview) > 60 else preview

        impressions = int(row.get("Impressions", 0))
        reactions = int(row.get("Reactions", 0))
        comments = int(row.get("Comments", 0))
        saves = int(row.get("Saves", 0))
        score = int(row.get("Engagement Score", 0))

        formatted_posts.append(
            f"{preview_short} | {impressions} | {reactions} | {comments} | {saves} | {score}"
        )

        top_post_records.append(
            {
                "post_preview": preview,
                "impressions": impressions,
                "reactions": reactions,
                "comments": comments,
                "saves": saves,
                "engagement_score": score,
            }
        )

    return "\n".join(formatted_posts), top_post_records


def generate_roadmap(top_posts_content: str, model_name: str) -> Dict:
    """Uses Gemini to generate a 4-week roadmap in JSON format."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not found. Please setup your .env file.")

    client = genai.Client(api_key=api_key)

    user_prompt = f"""Here is my post performance data for the past month:

{top_posts_content}

OPERATIONAL INSTRUCTIONS:
{OPERATIONAL_INSTRUCTIONS}

TASK:
Generate a 4-week content roadmap.

CONSTRAINTS:
- Week 1 must use the highest-performing theme from last month.
- Week 3 must push the AI theme harder than other weeks.
- No two consecutive weeks can have the same primary theme.
- Every hook must be a tension or observation, never a question.
- Every angle must name one audience: aspiring PM / engineer considering PM / early career professional.

Output JSON only with this schema:
{{
  "roadmap": [
    {{
      "week": 1,
      "primary_theme": "",
      "type_a_angles": [
        {{"hook": "", "audience": ""}},
        {{"hook": "", "audience": ""}},
        {{"hook": "", "audience": ""}}
      ],
      "type_b_angle": {{
        "fact": "",
        "source_name": "",
        "source_url": "",
        "interpretation": "",
        "audience": "",
        "verified": true,
        "fallback_if_unverified": ""
      }},
      "resource_drop": "yes or no",
      "rationale": ""
    }}
  ],
  "weak_angles_for_experience_extractor": [
    {{"week": 4, "angle": 1, "reason": ""}},
    {{"week": 4, "angle": 2, "reason": ""}}
  ],
  "experience_extractor_required": true,
  "experience_extractor_questions": [
    "What is one thing that happened at work this week that surprised me?",
    "What is a question someone asked me that I did not have a clean answer for?",
    "What is something I believed 2 years ago that I now think differently about?"
  ]
}}
"""

    print("\n[INFO] Strategist is analyzing data and connecting to Gemini...")
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
        ),
    )
    return extract_json_object(response.text)


def print_roadmap_summary(roadmap_data: Dict) -> None:
    """Prints a readable summary of the roadmap JSON."""
    roadmap = roadmap_data.get("roadmap", [])
    print("\n\n===========================================")
    print("          GENERATED STRATEGY ANGLES        ")
    print("===========================================\n")

    for week in roadmap:
        week_num = week.get("week", "?")
        theme = week.get("primary_theme", "Unknown theme")
        resource = week.get("resource_drop", "no")
        rationale = week.get("rationale", "")
        print(f"Week {week_num} | Theme: {theme} | Resource drop: {resource}")
        type_a_angles = week.get("type_a_angles", [])
        for idx, angle in enumerate(type_a_angles, start=1):
            hook = angle.get("hook", "")
            audience = angle.get("audience", "")
            print(f"  A{idx}. {hook} [{audience}]")

        type_b = week.get("type_b_angle", {})
        fact = type_b.get("fact", "")
        interpretation = type_b.get("interpretation", "")
        source_url = type_b.get("source_url", "")
        verified = type_b.get("verified", False)
        print(f"  B. {fact} | {interpretation}")
        print(f"     Source: {source_url} | verified={verified}")
        print(f"  Why this week: {rationale}")
        print("")

    weak = roadmap_data.get("weak_angles_for_experience_extractor", [])
    if weak:
        print("Flagged weak angles for experience extractor:")
        for item in weak:
            print(f"- Week {item.get('week')} Angle {item.get('angle')}: {item.get('reason', '')}")

    print("\n===========================================")
    print("JSON output saved for Layer 2 handoff.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Layer 1 extractor: analytics -> 4-week roadmap JSON for Layer 2."
    )
    parser.add_argument("--file", type=str, default="Linkedin Data.xlsx", help="Path to analytics xlsx.")
    parser.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="Number of top posts to feed into the strategist model.",
    )
    parser.add_argument(
        "--json_out",
        type=str,
        default="layer1_output.json",
        help="Path to save machine-readable roadmap output.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Gemini model to use.",
    )
    args = parser.parse_args()

    print("\n--- Layer 1: Analytics-Driven Theme Extractor ---")
    print(f"Reading data from '{args.file}'...")

    try:
        top_posts_string, top_post_records = process_analytics(args.file, args.top_n)
        print(f"Successfully processed analytics and identified top {args.top_n} performing posts.")

        roadmap_data = generate_roadmap(top_posts_string, args.model)
        roadmap_data["metadata"] = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_file": args.file,
            "top_n": args.top_n,
            "model": args.model,
            "top_posts": top_post_records,
        }

        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(roadmap_data, f, indent=2, ensure_ascii=True)

        print_roadmap_summary(roadmap_data)
        print(f"\n[INFO] Wrote Layer 1 output JSON to: {args.json_out}")
        print("[INFO] Next: feed this into layer2_idea_selection.py")
    except Exception as e:
        print(f"Error: {e}")
