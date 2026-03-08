from langchain_mistralai.chat_models import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from typing import List
from pypdf import PdfReader
import json

load_dotenv()

# -------------------------------
# 1. Initialize model
# -------------------------------
model = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0.7
)

# -------------------------------
# 2. Define Pydantic model
# -------------------------------
class ResumeAnalyzer(BaseModel):
    match_score: int
    missing_skills: List[str]
    strengths: List[str]
    suggestion: str

# -------------------------------
# 3. Output Parser
# -------------------------------
parser = PydanticOutputParser(pydantic_object=ResumeAnalyzer)

# -------------------------------
# 4. Prompt Template
# -------------------------------
prompt_template = PromptTemplate(
    input_variables=["resume_text", "job_description", "format_instructions"],
    template="""
You are an expert AI recruiter.

Analyze the resume against the job description.

Resume:
{resume_text}

Job Description:
{job_description}

Instructions:
1. Compare resume skills with job requirements.
2. Calculate a match_score from 0 to 100.
3. Identify missing skills.
4. Identify strengths from the resume.
5. Give a short suggestion to improve the resume.

Return output strictly in JSON format.

{format_instructions}
"""
)

# -------------------------------
# 5. Function to extract PDF text
# -------------------------------
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text

# -------------------------------
# 6. Get resume PDF
# -------------------------------
pdf_path = input("Enter Resume PDF path:\n")

resume_text = extract_text_from_pdf(pdf_path)

# -------------------------------
# 7. Get job description
# -------------------------------
job_description = input("\nPaste Job Description:\n")

# -------------------------------
# 8. Create final prompt
# -------------------------------
final_prompt = prompt_template.format(
    resume_text=resume_text,
    job_description=job_description,
    format_instructions=parser.get_format_instructions()
)

# -------------------------------
# 9. Invoke model
# -------------------------------
response = model.invoke([HumanMessage(content=final_prompt)])

# -------------------------------
# 10. Parse output
# -------------------------------
try:
    raw = response.content.strip()

    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        raw = raw.rsplit("```", 1)[0].strip()

    analysis = parser.parse(raw)

    print("\nAI Resume Analysis:\n")
    print(json.dumps(analysis.model_dump(), indent=4))

except Exception as e:
    print("Error parsing output:", str(e))
    print("Raw response:", response.content)