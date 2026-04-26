import argparse
import json
import os
import re
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

SYSTEM_PROMPT = """You are a content strategist for Sanket Kumar Katore.
Senior PM at Mastercard. Journey: Mech Eng to Data Eng to PM.
Audience: aspiring PMs, engineers, early-career professionals.
Content rule: lived experience only. No theory. No hype.

Always follow the requested output format exactly."""

IDEA_NORMALIZATION_PROMPT = """Extract individual ideas from the text below.
For each idea output one line in this exact format:
[observation] | [tension] | [anchor]

observation = what happened or was noticed (one sentence)
tension     = the uncomfortable truth or contradiction inside it
anchor      = the specific detail: role, company, year, or number
             If no anchor exists write: NEEDS ANCHOR

Rules:
- One line per idea
- Do not invent details not present in the text
- If an idea has no clear tension, write: TENSION UNCLEAR
- Output the lines only. No preamble. No numbering.

INPUT:
{idea_text}
"""

TREND_NORMALIZATION_PROMPT = """For each post below extract the core topic and the angle taken.
Output one line per post in this exact format:
[topic] | [engagement_score] | [angle_taken] | [gap]

topic            = 2-4 word subject of the post
engagement_score = likesCount + (3 * commentsCount)
angle_taken      = the specific perspective this creator used
gap              = what angle on this topic has NOT been covered
                   Think from the perspective of someone who
                   transitioned from engineering to PM.
                   If no gap exists write: NO GAP

Output lines only. No preamble.

FILTERED POSTS JSON:
{filtered_posts_json}
"""

INTERSECTION_PROMPT = """THIS WEEK'S THEME: {theme}

INPUT 1 - IDEA LIST (normalized):
{idea_lines}

INPUT 2 - EXPERIENCE THIS WEEK (normalized):
{experience_line}

INPUT 3 - TRENDS (normalized):
{trend_lines}

TASK:
Output exactly 3 ranked post angles.

For each angle output:
RANK: [1/2/3]
HOOK: [opening line of the post - one sentence, no question]
FORMAT: [narrative / framework / contrarian / myth / lesson]
ANCHOR: [specific detail to include: role, company, year, number]
THEME MATCH: [yes / partial / no]
TREND GAP: [gap this fills / none]
CONFIDENCE: [high / medium / low]
WHY: [one sentence rationale]

RANKING RULES (apply in order):
1. Has anchor - ideas marked NEEDS ANCHOR rank last
2. Matches this week's theme
3. Fills a trend gap competitors have not covered
4. Serves aspiring PM audience directly

If experience input has no match in idea list - include it
as a standalone angle. Fresh observations outrank stale ideas.

Output the 3 angles only. No preamble. No extra commentary.
"""

HEADLINE_KEYWORDS = [
    "product manager",
    "pm",
    "product lead",
    "head of product",
]
TARGET_HASHTAGS = {
    "#productmanagement",
    "#pm",
    "#productmanager",
    "#careerswitch",
    "#aspiring",
}
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "about",
    "your",
    "their",
    "have",
    "has",
    "had",
    "was",
    "were",
    "are",
    "our",
}


def sanitize_text(value: str) -> str:
    """Normalizes whitespace for prompt-safe one-line text."""
    return re.sub(r"\s+", " ", str(value or "")).strip()


def parse_int(value) -> int:
    """Converts unknown numeric fields into an int."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)

    text = str(value).strip()
    if not text:
        return 0

    text = text.replace(",", "")
    match = re.search(r"-?\d+(\.\d+)?", text)
    if not match:
        return 0
    return int(float(match.group(0)))


def read_json_file(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def resolve_theme(theme: Optional[str], layer1_json_path: str, week: int) -> str:
    """Resolves theme from explicit input or Layer 1 JSON output."""
    if theme:
        return sanitize_text(theme)

    if not os.path.exists(layer1_json_path):
        raise ValueError(
            f"Theme not provided and Layer 1 JSON '{layer1_json_path}' was not found. "
            "Pass --theme or generate layer1_output.json first."
        )

    layer1_data = read_json_file(layer1_json_path)
    roadmap = layer1_data.get("roadmap", [])
    for item in roadmap:
        if parse_int(item.get("week")) == week:
            resolved_theme = sanitize_text(item.get("primary_theme", ""))
            if resolved_theme:
                return resolved_theme

    raise ValueError(
        f"Could not find week {week} theme in '{layer1_json_path}'. "
        "Pass --theme explicitly."
    )


def get_hashtags(post: Dict) -> List[str]:
    hashtags = post.get("hashtags", [])
    if isinstance(hashtags, str):
        hashtags = re.findall(r"#\w+", hashtags)
    if not isinstance(hashtags, list):
        return []
    return [sanitize_text(tag).lower() for tag in hashtags if sanitize_text(tag)]


def get_headline(post: Dict) -> str:
    author = post.get("author", {}) if isinstance(post.get("author", {}), dict) else {}
    headline = post.get("authorHeadline") or author.get("headline") or ""
    return sanitize_text(headline)


def get_post_text(post: Dict) -> str:
    return sanitize_text(post.get("text", ""))


def compute_engagement_score(post: Dict) -> Tuple[int, int, int]:
    likes = parse_int(post.get("likesCount", post.get("engagement", {}).get("totalReactions", 0)))
    comments = parse_int(post.get("commentsCount", post.get("engagement", {}).get("totalComments", 0)))
    score = likes + (3 * comments)
    return score, likes, comments


def infer_topic_key(post_text: str) -> str:
    """Builds a coarse dedup key from post text."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", post_text.lower())
    words = [w for w in cleaned.split() if len(w) > 2 and w not in STOPWORDS]
    return " ".join(words[:8]) if words else "unknown-topic"


def prefilter_trends(posts: List[Dict]) -> Tuple[List[Dict], Dict]:
    """Applies backend pre-filtering before LLM normalization."""
    counts = {
        "input_posts": len(posts),
        "filtered_score": 0,
        "filtered_headline": 0,
        "filtered_hashtags": 0,
        "filtered_empty_text": 0,
        "deduped": 0,
        "selected": 0,
    }

    dedup: Dict[str, Dict] = {}

    for post in posts:
        score, likes, comments = compute_engagement_score(post)
        if score <= 50:
            counts["filtered_score"] += 1
            continue

        headline = get_headline(post).lower()
        if not any(keyword in headline for keyword in HEADLINE_KEYWORDS):
            counts["filtered_headline"] += 1
            continue

        hashtags = get_hashtags(post)
        if not any(tag in TARGET_HASHTAGS for tag in hashtags):
            counts["filtered_hashtags"] += 1
            continue

        text = get_post_text(post)
        if not text:
            counts["filtered_empty_text"] += 1
            continue

        key = infer_topic_key(text)
        normalized = {
            "id": post.get("id", ""),
            "url": post.get("url", ""),
            "author_name": sanitize_text(post.get("authorName", "")),
            "author_headline": get_headline(post),
            "text": text,
            "hashtags": hashtags,
            "created_at": post.get("createdAt", ""),
            "likes_count": likes,
            "comments_count": comments,
            "engagement_score": score,
        }

        if key in dedup:
            counts["deduped"] += 1
            if score > dedup[key]["engagement_score"]:
                dedup[key] = normalized
        else:
            dedup[key] = normalized

    filtered = sorted(dedup.values(), key=lambda x: x["engagement_score"], reverse=True)[:20]
    counts["selected"] = len(filtered)
    return filtered, counts


def parse_pipe_lines(raw_text: str, min_parts: int) -> List[List[str]]:
    """Parses normalized rows from pipe-separated text."""
    rows: List[List[str]] = []
    for line in raw_text.splitlines():
        line = sanitize_text(line)
        if not line or "|" not in line:
            continue
        parts = [sanitize_text(part) for part in line.split("|")]
        if len(parts) < min_parts:
            continue
        rows.append(parts[:min_parts])
    return rows


def parse_idea_records(raw_text: str) -> List[Dict]:
    rows = parse_pipe_lines(raw_text, min_parts=3)
    return [
        {
            "observation": row[0],
            "tension": row[1],
            "anchor": row[2],
        }
        for row in rows
    ]


def parse_trend_records(raw_text: str) -> List[Dict]:
    rows = parse_pipe_lines(raw_text, min_parts=4)
    records: List[Dict] = []
    for row in rows:
        records.append(
            {
                "topic": row[0],
                "engagement_score": parse_int(row[1]),
                "angle_taken": row[2],
                "gap": row[3],
            }
        )
    return records


def extract_anchor_from_experience_shift(shift_text: str) -> str:
    """Extracts a likely anchor from weekly experience shift text."""
    text = sanitize_text(shift_text)
    if not text:
        return "NEEDS ANCHOR"

    has_year = re.search(r"\b(19|20)\d{2}\b", text) is not None
    has_number = re.search(r"\b\d+\+?\b", text) is not None
    has_anchor_term = re.search(
        r"\b(mastercard|linkedin|pm|product manager|data engineer|engineering|interview|offer|role|team)\b",
        text,
        flags=re.IGNORECASE,
    ) is not None

    return text if (has_year or has_number or has_anchor_term) else "NEEDS ANCHOR"


def build_experience_record(event: str, question: str, shift: str) -> Dict:
    observation = sanitize_text(event) or "No event provided this week."
    tension = sanitize_text(question) or "No unanswered question provided this week."
    anchor = extract_anchor_from_experience_shift(shift)
    return {"observation": observation, "tension": tension, "anchor": anchor}


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not found. Please setup your .env file.")
    return genai.Client(api_key=api_key)


def llm_call(client: genai.Client, model: str, prompt: str, temperature: float) -> str:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=temperature,
        ),
    )
    return (response.text or "").strip()


def normalize_ideas(client: genai.Client, model: str, raw_idea_text: str) -> Tuple[str, List[Dict]]:
    prompt = IDEA_NORMALIZATION_PROMPT.format(idea_text=raw_idea_text)
    raw_output = llm_call(client, model, prompt, temperature=0.2)
    records = parse_idea_records(raw_output)

    if not records:
        # Fallback record to keep the pipeline running when output format drifts.
        records = [
            {
                "observation": sanitize_text(raw_idea_text[:220]),
                "tension": "TENSION UNCLEAR",
                "anchor": "NEEDS ANCHOR",
            }
        ]
    return raw_output, records


def normalize_trends(client: genai.Client, model: str, filtered_posts: List[Dict]) -> Tuple[str, List[Dict]]:
    if not filtered_posts:
        fallback = "NO_TREND_DATA | 0 | no external trend signal this week | NO GAP"
        return fallback, parse_trend_records(fallback)

    filtered_json = json.dumps(filtered_posts, indent=2, ensure_ascii=True)
    prompt = TREND_NORMALIZATION_PROMPT.format(filtered_posts_json=filtered_json)
    raw_output = llm_call(client, model, prompt, temperature=0.2)
    records = parse_trend_records(raw_output)

    if not records:
        fallback = "NO_TREND_DATA | 0 | trend normalization failed | NO GAP"
        return fallback, parse_trend_records(fallback)
    return raw_output, records


def format_idea_lines(idea_records: List[Dict]) -> str:
    lines = [
        f"{record['observation']} | {record['tension']} | {record['anchor']}"
        for record in idea_records
    ]
    return "\n".join(lines)


def format_trend_lines(trend_records: List[Dict]) -> str:
    lines = [
        f"{record['topic']} | {record['engagement_score']} | {record['angle_taken']} | {record['gap']}"
        for record in trend_records
    ]
    return "\n".join(lines)


def parse_ranked_angles(raw_text: str) -> List[Dict]:
    """Parses RANK/HOOK/FORMAT/... output blocks into structured JSON."""
    field_map = {
        "RANK": "rank",
        "HOOK": "hook",
        "FORMAT": "format",
        "ANCHOR": "anchor",
        "THEME MATCH": "theme_match",
        "TREND GAP": "trend_gap",
        "CONFIDENCE": "confidence",
        "WHY": "why",
    }

    angles: List[Dict] = []
    current: Dict = {}
    last_key: Optional[str] = None

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = re.match(r"^([A-Z ]+):\s*(.*)$", line)
        if match:
            label = match.group(1).strip()
            value = sanitize_text(match.group(2))
            mapped = field_map.get(label)

            if mapped == "rank":
                if current:
                    angles.append(current)
                current = {"rank": parse_int(value)}
                last_key = "rank"
                continue

            if mapped:
                current[mapped] = value
                last_key = mapped
                continue

        if current and last_key and last_key != "rank":
            current[last_key] = f"{current[last_key]} {sanitize_text(line)}".strip()

    if current:
        angles.append(current)

    angles = sorted(
        angles,
        key=lambda angle: angle.get("rank", 999),
    )
    return angles[:3]


def run_intersection_filter(
    client: genai.Client,
    model: str,
    theme: str,
    idea_records: List[Dict],
    experience_record: Dict,
    trend_records: List[Dict],
) -> Tuple[str, List[Dict]]:
    idea_lines = format_idea_lines(idea_records)
    trend_lines = format_trend_lines(trend_records)
    experience_line = (
        f"{experience_record['observation']} | "
        f"{experience_record['tension']} | "
        f"{experience_record['anchor']}"
    )

    prompt = INTERSECTION_PROMPT.format(
        theme=theme,
        idea_lines=idea_lines,
        experience_line=experience_line,
        trend_lines=trend_lines,
    )

    raw_output = llm_call(client, model, prompt, temperature=0.3)
    ranked_angles = parse_ranked_angles(raw_output)
    return raw_output, ranked_angles


def prompt_if_missing(value: Optional[str], question: str) -> str:
    if value:
        return value
    try:
        return input(question).strip()
    except EOFError:
        return ""


def print_ranked_angles(theme: str, ranked_angles: List[Dict]) -> None:
    print("\n===========================================")
    print("     LAYER 2 OUTPUT: RANKED POST ANGLES    ")
    print("===========================================\n")
    print(f"Theme: {theme}\n")

    if not ranked_angles:
        print("No ranked angles were parsed from model output.")
        return

    for angle in ranked_angles:
        print(f"RANK: {angle.get('rank', '?')}")
        print(f"HOOK: {angle.get('hook', '')}")
        print(f"FORMAT: {angle.get('format', '')}")
        print(f"ANCHOR: {angle.get('anchor', '')}")
        print(f"THEME MATCH: {angle.get('theme_match', '')}")
        print(f"TREND GAP: {angle.get('trend_gap', '')}")
        print(f"CONFIDENCE: {angle.get('confidence', '')}")
        print(f"WHY: {angle.get('why', '')}")
        print("")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Layer 2 idea selection: normalize ideas + trends + experience and rank top 3 angles."
    )
    parser.add_argument("--theme", type=str, default=None, help="Manual weekly theme override.")
    parser.add_argument(
        "--layer1_json",
        type=str,
        default="layer1_output.json",
        help="Layer 1 JSON file used to auto-resolve weekly theme.",
    )
    parser.add_argument("--week", type=int, default=1, help="Week number to read from Layer 1 output.")
    parser.add_argument(
        "--idea_file",
        type=str,
        default="idea_list.txt",
        help="Path to raw idea-list text (Google Doc export).",
    )
    parser.add_argument("--ideas_text", type=str, default=None, help="Raw idea text override.")
    parser.add_argument(
        "--scraper_json",
        type=str,
        default="scraper_output.json",
        help="Path to scraper JSON array.",
    )
    parser.add_argument("--experience_event", type=str, default=None, help="Weekly experience event answer.")
    parser.add_argument(
        "--experience_question",
        type=str,
        default=None,
        help="Weekly unanswered question answer.",
    )
    parser.add_argument(
        "--experience_shift",
        type=str,
        default=None,
        help="What changed in your thinking over 2 years.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Gemini model to use for normalization + ranking.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="layer2_output.json",
        help="Path to save machine-readable ranked angles.",
    )
    args = parser.parse_args()

    print("\n--- Layer 2: Weekly Idea Selection ---")

    try:
        theme = resolve_theme(args.theme, args.layer1_json, args.week)
        print(f"[INFO] Theme resolved: {theme}")

        if args.ideas_text:
            idea_text = args.ideas_text.strip()
        elif os.path.exists(args.idea_file):
            idea_text = read_text_file(args.idea_file)
        else:
            print(
                f"[WARN] Idea file '{args.idea_file}' not found. "
                "Provide --ideas_text or pipe text via stdin."
            )
            idea_text = sys.stdin.read().strip()

        if not idea_text:
            raise ValueError("No idea list text found. Provide --ideas_text, --idea_file, or stdin.")

        if os.path.exists(args.scraper_json):
            scraper_raw = read_json_file(args.scraper_json)
            if isinstance(scraper_raw, list):
                scraper_posts = scraper_raw
            else:
                scraper_posts = scraper_raw.get("posts", [])
        else:
            print(f"[WARN] Scraper file '{args.scraper_json}' not found. Running without trend data.")
            scraper_posts = []

        event = prompt_if_missing(
            args.experience_event,
            "Experience Q1 - What is one thing that happened at work this week that surprised me? ",
        )
        question = prompt_if_missing(
            args.experience_question,
            "Experience Q2 - What is a question someone asked me that I did not have a clean answer for? ",
        )
        shift = prompt_if_missing(
            args.experience_shift,
            "Experience Q3 - What is something I believed 2 years ago that I now think differently about? ",
        )
        experience_record = build_experience_record(event, question, shift)

        filtered_trends, filter_summary = prefilter_trends(scraper_posts)
        print(
            "[INFO] Trend pre-filter summary: "
            f"{filter_summary['input_posts']} input -> {filter_summary['selected']} selected"
        )

        client = get_client()

        print("[INFO] Normalizing idea list via Gemini...")
        ideas_raw_output, idea_records = normalize_ideas(client, args.model, idea_text)
        print(f"[INFO] Normalized {len(idea_records)} idea records.")

        print("[INFO] Normalizing trends via Gemini...")
        trends_raw_output, trend_records = normalize_trends(client, args.model, filtered_trends)
        print(f"[INFO] Normalized {len(trend_records)} trend records.")

        print("[INFO] Running intersection filter and ranking top 3 angles...")
        intersection_raw_output, ranked_angles = run_intersection_filter(
            client=client,
            model=args.model,
            theme=theme,
            idea_records=idea_records,
            experience_record=experience_record,
            trend_records=trend_records,
        )

        print_ranked_angles(theme, ranked_angles)

        output_payload = {
            "metadata": {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "model": args.model,
                "week": args.week,
                "theme": theme,
            },
            "inputs": {
                "layer1_json": args.layer1_json,
                "idea_file": args.idea_file if os.path.exists(args.idea_file) else None,
                "scraper_json": args.scraper_json if os.path.exists(args.scraper_json) else None,
                "experience": experience_record,
            },
            "prefilter_summary": filter_summary,
            "normalized_ideas": idea_records,
            "normalized_trends": trend_records,
            "ranked_angles": ranked_angles,
            "raw_model_output": {
                "ideas": ideas_raw_output,
                "trends": trends_raw_output,
                "intersection": intersection_raw_output,
            },
        }

        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(output_payload, f, indent=2, ensure_ascii=True)

        print(f"[INFO] Wrote Layer 2 output JSON to: {args.output_json}")
    except Exception as e:
        print(f"Error: {e}")
