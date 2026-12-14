from app.evolution.configuration_registry import digest
from app.evolution.schemas import PromptRevision

PROMPTS = {
    "uncertainty": ("policy_generation",
                    "If the available evidence cannot answer the question, state what is missing. "
                    "Keep citations tied to the claims they support and preserve the existing escalation rules."),
    "grounding": ("policy_generation",
                  "Use the supplied evidence to support each material claim. "
                  "Cover all required parts of the request and state any gap explicitly."),
    "routing": ("agent_routing",
                "Identify the customer goal and distinguish requests for policy, account information, "
                "and authorized actions. Ask for clarification when available context does not distinguish them."),
    "planning": ("agent_planning",
                 "Verify that each planned step has a prerequisite or an explicit purpose. "
                 "Respect existing tool permissions and review requirements at every step."),
}


def proposal(prompt_id: str) -> PromptRevision:
    target, instruction = PROMPTS[prompt_id]
    return PromptRevision(prompt_id=prompt_id, target=target, instruction=instruction,
                          version=digest([prompt_id, target, instruction]))
