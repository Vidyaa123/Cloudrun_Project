from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

summariser_agent = LlmAgent(
    name="summariser",
    model=LiteLlm(model="gemini/gemini-2.5-flash"),
    instruction="""You are a concise summariser.
When given a piece of text, return ONLY a bullet-point summary (3-5 bullets).
Each bullet must be under 20 words.
Do not add preamble or closing remarks.""",
)