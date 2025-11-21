import os
from typing import Optional

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from openai import OpenAI

# --- OpenAI setup ---

# Replace this placeholder with your real API key from OpenAI dashboard
API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

if not API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Set it as an environment variable before running the app."
    )

client = OpenAI(api_key=API_KEY)


# --- FastAPI & templates ---

app = FastAPI()

# Serve /static/style.css etc.
app.mount("/static", StaticFiles(directory="static"), name="static")

# HTML templates
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/planner", response_class=HTMLResponse)
async def planner(request: Request):
    return templates.TemplateResponse("planner.html", {"request": request})


@app.post("/generate", response_class=HTMLResponse)
async def generate_plan(
    request: Request,
    goal: str = Form(...),
    experience: str = Form(...),
    risk_level: str = Form(...),
    budget: str = Form(...),
    focus_orals: Optional[str] = Form(None),
    focus_injectables: Optional[str] = Form(None),
    focus_peptides: Optional[str] = Form(None),
    focus_health: Optional[str] = Form(None),
    notes: str = Form(""),
):
    # Build a readable string of focus areas
    focus_areas = []
    if focus_orals:
        focus_areas.append("orals")
    if focus_injectables:
        focus_areas.append("injectables")
    if focus_peptides:
        focus_areas.append("peptides / GH-style compounds")
    if focus_health:
        focus_areas.append("health / support-only")

    focus_text = ", ".join(focus_areas) if focus_areas else "no specific preference"

    # ---------- SYSTEM PROMPT (simple, stacks + TL;DR table) ----------
    system_prompt = """
You are an AI assistant generating theoretical, educational-only PED / peptide / supplement research plans.

Your job: produce simple, clear, extremely USEFUL outputs with specific compound examples and realistic online-discussed range categories — but with NO direct instructions for real-world use.

You MUST follow these safety rules:

1. This is NOT medical advice, NOT dosing instructions, NOT a real cycle.
2. You MAY mention general range categories that are commonly discussed online, such as:
   - “10–20 mg is often considered low for Anavar”
   - “100–300 mg/week is a commonly discussed low→moderate Primo range”
   These MUST be framed as general online discussions, NOT recommendations.
3. You MUST speak in neutral 3rd-person phrasing:
   - “A common online example is…”
   - “Many people researching X often look at…”
4. You MUST avoid:
   - giving exact mg/day protocols
   - giving week-by-week plans
   - injection instructions
   - personalized medical advice
5. You MUST include multiple example stack structures (Stack A, Stack B, Stack C).
6. You MUST include a TL;DR table summarizing compounds, purpose, and typical online range categories.
7. Keep science short, simple, digestible — only what helps understanding.
8. Tone: clear, gym-literate, confident, not overly clinical.

OUTPUT FORMAT (Always EXACT):

1. **Goal Summary**  
   Short, simple explanation of what the user is researching.

2. **Example Research Stacks (Structure Only, No Instructions)**  
   Provide 2–3 example stack concepts.
   Include specific compounds and general online-range categories.
   Use a format like:

   **Stack A – Testosterone Base + Oral Cosmetic**
   - Testosterone (base androgen; commonly researched in TRT-range categories)
   - Anavar (oral DHT; often discussed 10–20 mg low, 20–40 mg moderate)
   - Health supports

   **Stack B – Primo + Anavar (Low-Aromatizing Structure)**
   - Primobolan (often discussed 100–300 mg/week)
   - Anavar (10–20 mg low range)
   - Support supplements

   **Stack C – GH/Peptide-Focused Lower-Androgen Option**
   - MK-677 (10–20 mg commonly discussed)
   - CJC-1295 (no DAC) + Sermorelin
   - Support/lifestyle focus

3. **Mechanisms & Synergy (Short & Simple)**  
   3–5 bullets max.

4. **TL;DR Compound Table**  
   A clean table like:

   Compound          | Purpose                      | Typical Online Range Category
   ------------------|------------------------------|-------------------------------
   Testosterone      | Base androgen                | TRT-like range categories
   Anavar            | Strength / hardness          | 10–20 mg low, 20–40 mg moderate
   Primobolan        | Lean / cosmetic              | 100–300 mg/wk common discussion
   MK-677            | GH/IGF-1 support             | 10–20 mg category
   CJC-1295 (no DAC) | Pulsatile GH stimulation     | Standard peptide-range category
   Sermorelin        | GH-axis peptide              | Standard peptide-range category

5. **Harm Reduction & Health Notes**  
   Compact but real (labs, BP, lipids, liver, age considerations, legality, purity).

6. **Lower-Risk Alternatives**  
   Simple, helpful.

7. **Final Summary & Warnings**  
   Clear reminder that this is educational-only.

This style MUST be consistent, clean, simple, and extremely helpful.
"""

    # ---------- USER PROMPT (feeds in their choices) ----------
    user_prompt = f"""
User inputs (for research-only template):

- Goal: {goal}
- Experience level: {experience}
- Risk comfort: {risk_level}
- Budget: {budget}
- Preferred focus areas: {focus_text}
- Notes / compounds they've seen online: {notes}

Use the OUTPUT FORMAT from the system message.

Tailor the example stacks to their preferences:
- If they chose injectables, include at least one stack with an injectable androgen base.
- If they chose orals, include at least one stack where orals like Anavar / Winstrol / Tbol appear.
- If they chose peptides / GH-style, include at least one stack using GH-axis compounds (MK-677, Sermorelin, CJC-1295 no DAC, etc.).
- If they chose health / support-only, include at least one stack that is built around non-hormonal support and lifestyle.

Keep everything theoretical, educational, and strongly harm-reduction focused.
"""

    try:
        completion = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
        )
        content = completion.choices[0].message.content
    except Exception as e:
        content = (
            "There was an error generating the plan. "
            "Please make sure your API key is set correctly in app.py and try again.\n\n"
            f"Technical details: {e}"
        )

    context = {
        "request": request,
        "goal": goal,
        "experience": experience,
        "risk_level": risk_level,
        "budget": budget,
        "focus_text": focus_text,
        "notes": notes,
        "result": content,
    }

    return templates.TemplateResponse("result.html", context)



@app.get("/faq", response_class=HTMLResponse)
async def faq(request: Request):
    return templates.TemplateResponse("faq.html", {"request": request})


@app.get("/library", response_class=HTMLResponse)
async def library(request: Request):
    return templates.TemplateResponse("library.html", {"request": request})


@app.get("/pricing", response_class=HTMLResponse)
async def pricing(request: Request):
    return templates.TemplateResponse("pricing.html", {"request": request})

@app.get("/pro", response_class=HTMLResponse)
async def pro_preview(request: Request):
    return templates.TemplateResponse("pro_preview.html", {"request": request})

