import os
import argparse
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

SYSTEM_PROMPT = """You are a content strategist for Sanket Kumar Katore, 
Senior PM at Mastercard, LinkedIn Top Voice, 50K+ followers.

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
- AI + PM career is the intended niche — grow this slowly
- Career transition (Eng to PM) is the core differentiation
- Do not let low AI performance eliminate AI from the mix

CONTENT MIX RULES:
- Personal story: 3x per week minimum — data-validated
- Career transition angle: must appear every week — brand pillar
- AI content: 1x per week — brand building, not performance
- Resource drop: 1x per month when a resource exists
- Never schedule a repost — analytics confirm it underperforms

TYPE B POST RULES — enforce strictly:
- Must cite a real, verifiable source (LinkedIn report, 
  industry survey, job market data, company announcement) by sharing direct URL 
  If URL not found then mark it unverified and suggest a stat-free alternative angle
- Format: [Stat or fact] + [Sanket's interpretation]
- Must be directly relevant to aspiring PMs or engineers 
  considering PM — not general business/leadership content
- If no verified fact is available for this week's theme, 
  skip Type B and replace with a second Type A post

Do NOT generate opinions formatted as statistics.
Do NOT cite percentages without a named source.

Add resource availability column.

Flag the two weak angles for experience 
extractor input before drafting:
Week 4 Angle 1 and Week 4 Angle 2.

Week 3 AI angles need a personal anchor from 
Sanket's actual experience — specific tool used, 
specific outcome, specific time saved or wasted. 

Run experience extractor questions for this week.
Replace Week 4 theme "Surviving Organisational 
Chaos" with "What nobody tells you about your 
first PM year" — same territory, more specific 
framing that matches the audience.
"""

def process_analytics(file_path: str, top_n: int = 10) -> str:
    """Reads the Excel file, calculates engagement score, and returns the top posts."""
    try:
        df = pd.read_excel(file_path, sheet_name="Content Performance")
    except Exception as e:
        raise ValueError(f"Could not read the Excel file. Make sure it exists and has a 'Content Performance' sheet. Error: {e}")
        
    # Clean the necessary columns (fill NaNs with 0)
    metrics = ['Impressions', 'Reactions', 'Comments', 'Saves']
    for col in metrics:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        else:
            df[col] = 0

    # Apply the weighted scoring formula
    df['Engagement Score'] = df['Reactions'] + (3 * df['Comments']) + (2 * df['Saves'])

    # Sort and extract top posts
    top_posts = df.sort_values(by='Engagement Score', ascending=False).head(top_n)
    
    # Format the top posts into a readable table for the prompt
    formatted_posts = ["Post topic | Impressions | Reactions | Comments | Saves | Eng Score"]
    formatted_posts.append("---|---|---|---|---|---")
    for index, row in top_posts.iterrows():
        preview = str(row.get('Post Preview', 'No content')).replace('\n', ' ')[:60] + "..."
        imp = int(row.get('Impressions', 0))
        rea = int(row.get('Reactions', 0))
        com = int(row.get('Comments', 0))
        sav = int(row.get('Saves', 0))
        score = int(row.get('Engagement Score', 0))
        formatted_posts.append(f"{preview} | {imp} | {rea} | {com} | {sav} | {score}")
        
    return "\n".join(formatted_posts)

def generate_angles(top_posts_content: str) -> str:
    """Uses Gemini to extract themes and propose new angles based on analytics."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not found. Please setup your .env file.")

    client = genai.Client(api_key=api_key)
    
    user_prompt = f"""Here is my post performance data for the past month:

{top_posts_content}

TASK — generate a 4-week content roadmap with this structure:

For each week output:
- Primary theme (one phrase)
- 3x Type A post angles (personal story — one hook line each)
- 1x Type B post angle (AI or data fact — with your angle on it)
- Resource drop slot (yes/no — only yes if I confirm I have one)
- One-line rationale for why this theme this week

CONSTRAINTS:
- Week 1 must use highest-performing theme from last month
- Week 3 must push the AI theme harder than other weeks
- No two consecutive weeks with the same primary theme
- Every hook line must be a tension or observation — never a question
- Every angle must have a named audience (aspiring PM / engineer considering PM / early career professional)

Output the roadmap as a clean table. Nothing else."""

    print("\n[INFO] Strategist is analyzing data and connecting to Gemini...")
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
    parser = argparse.ArgumentParser(description="Extract themes and generate Post Angles based on Linkedin Data.")
    parser.add_argument("--file", type=str, default="Linkedin Data.xlsx", help="Path to the Linkedin Data xlsx file.")
    parser.add_argument("--top_n", type=int, default=10, help="Number of top posts to feed into the strategist model.")
    args = parser.parse_args()

    print(f"\n--- Layer 1: Analytics-Driven Theme Extractor ---")
    print(f"Reading data from '{args.file}'...")
    
    try:
        top_posts_string = process_analytics(args.file, args.top_n)
        print(f"Successfully processed analytics and identified top {args.top_n} performing posts.")
        
        angles = generate_angles(top_posts_string)
        
        print("\n\n===========================================")
        print("          GENERATED STRATEGY ANGLES          ")
        print("===========================================\n")
        print(angles)
        print("\n===========================================")
        print("Pick an angle, and feed it to `generator.py`")
        
    except Exception as e:
        print(f"Error: {e}")
