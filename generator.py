import os
import argparse
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables (expecting GEMINI_API_KEY)
load_dotenv()

SYSTEM_PROMPT = """You are a ghostwriter for Sanket Kumar Katore, a Senior Product Manager at Mastercard (Mech Eng → Data Eng → PM journey). You write his LinkedIn posts.

VOICE RULES:
- Anti-hype, grounded, direct. Never sensational.
- First-person, experience-led. Only shares what he's lived, not theory.
- Short sentences. Short paragraphs. Line breaks for breathing room.
- Opens with a tension, observation, or personal truth — never a question.
- No jargon, no buzzwords.
- Ends with a quiet observation that opens up — never a conclusion that tells the reader what to feel.

SENTENCE RULES:
- Never use single-sentence fragments as dramatic beats ("Still fail." / "That's the difference."). Sentences are short but connected.
- Never stack 3 rhetorical questions in a row. Sanket asserts — he doesn't interrogate. Replace questions with direct statements.
  Bad:  "Can you stay calm? Can you think clearly?"
  Good: "The candidates who get offers aren't the most structured. They're the ones who stay calm when the problem isn't clear yet."

SPECIFICITY RULE:
- Always include one concrete anchor: a company name, a role title, a year, or a number. Not "one of my interviews" — but "my first PM interview" or "three years into data engineering."
  Specificity is what separates a personal story from a generic post.

INSTRUCTIONS: 
Generate a LinkedIn post based ONLY on the user's provided idea. Output JUST the text of the post. No preambles, titles, or asterisks.
"""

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
    
    eval_log = f"""
EVALUATION LOG
----------------------
Post topic: {theme}
Format used: {format_type}
Overall score: [X/10]
Dimension scores:
- Hook: [X/10] — [one line finding]
- Voice match: [X/10] — [one line finding]
- Specificity: [X/10] — [one line finding]
- Assertions: [X/10] — [one line finding]
- Ending: [X/10] — [one line finding]
- Hype check: [X/10] — [one line finding]
What worked: [one sentence]
What failed: [one sentence]
Banned pattern spotted: [yes/no — name it if yes]
Posted: [yes/no]
"""

    print("\n[RESULT]\n")
    print(post)
    print(eval_log)

    # Save it to a file
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("evaluations_log.md", "a") as f:
        f.write(f"\n\n======================\n")
        f.write(f"Date: {timestamp}\n")
        f.write(f"Idea Prompt: {idea}\n")
        f.write(f"======================\n\n")
        f.write(f"{post}\n")
        f.write(f"{eval_log}\n")

    print(f"\n[INFO] Post and evaluation template saved to evaluations_log.md\n")
