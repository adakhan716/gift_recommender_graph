# =============================================================================
# Gift Recommender Graph -- A LangGraph Learning Project
# =============================================================================
# A user supplies recipient details, occasion, and budget with currency.
# Three specialists run in parallel, then a decision selects the final guide.
#
# START -> understand_gift_requirements
#               |-> suggest_practical_gift ----|
#               |-> suggest_sentimental_gift --|-> choose_gift_guide
#               |-> suggest_experience_gift ---|         |
#                                                (conditional)
#                                                /           \
#                                    budget_gift_guide   premium_gift_guide
#                                                \           /
#                                                     END
#
# Concepts: Pydantic state, parallel nodes, fan-in, conditional edges, compilation.
# Run: python gift_recommender_graph.py
# Dependencies: langgraph, langchain-openai, python-dotenv, pydantic
# =============================================================================

import sys
import operator
import json
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()


class GiftState(BaseModel):
    gift_request: str = ""
    gift_requirements: str = ""
    practical_suggestion: str = ""
    sentimental_suggestion: str = ""
    experience_suggestion: str = ""
    needs_premium_guide: bool = False
    guide_reason: str = ""
    final_suggestion: str = ""
    messages: Annotated[list, operator.add] = []


llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.7)


def understand_gift_requirements(state: GiftState) -> dict:
    response = llm.invoke(
        f"You are a thoughtful gift adviser. User request: {state.gift_request}\n"
        "Summarize the recipient, their interests, the occasion, and the maximum budget "
        "with currency. Preserve all stated preferences and restrictions. "
        "Mark missing details as unspecified rather than inventing them. "
        "Use simple English and keep the summary brief."
    )
    return {
        "gift_requirements": response.content,
        "messages": [f"[understand_gift_requirements] {response.content}"]
    }


def suggest_practical_gift(state: GiftState) -> dict:
    response = llm.invoke(
        "You are a practical gift specialist. "
        f"User request: {state.gift_request}\nRequirements: {state.gift_requirements}\n"
        "Suggest ONE gift useful in the recipient's daily life, within their budget. "
        "Include the gift name, why it suits the person and occasion, and an estimated "
        "cost in the stated currency. Label costs as estimates; do not claim live prices "
        "or availability. If no budget or currency is supplied, avoid numeric prices. "
        "Use simple English and keep it under 5 sentences."
    )
    return {
        "practical_suggestion": response.content,
        "messages": ["[suggest_practical_gift] Done"]
    }


def suggest_sentimental_gift(state: GiftState) -> dict:
    response = llm.invoke(
        "You are a sentimental gift specialist. "
        f"User request: {state.gift_request}\nRequirements: {state.gift_requirements}\n"
        "Suggest ONE personal, emotionally meaningful gift within the budget. "
        "Include the gift name, a personalization idea based on the supplied details, "
        "and an estimated cost in the stated currency. Do not invent shared memories. "
        "Label costs as estimates; do not claim live prices or availability. "
        "If no budget or currency is supplied, avoid numeric prices. "
        "Use simple English and keep it under 5 sentences."
    )
    return {
        "sentimental_suggestion": response.content,
        "messages": ["[suggest_sentimental_gift] Done"]
    }


def suggest_experience_gift(state: GiftState) -> dict:
    response = llm.invoke(
        "You are an experience gift specialist. "
        f"User request: {state.gift_request}\nRequirements: {state.gift_requirements}\n"
        "Suggest ONE activity or experience instead of an object, within the budget. "
        "Include the activity, why it suits the recipient and occasion, and estimated "
        "total cost in the stated currency, including any companion needed. "
        "Label costs as estimates; do not claim live booking availability or prices. "
        "If no budget or currency is supplied, avoid numeric prices. "
        "Use simple English and keep it under 5 sentences."
    )
    return {
        "experience_suggestion": response.content,
        "messages": ["[suggest_experience_gift] Done"]
    }


def choose_gift_guide(state: GiftState) -> dict:
    response = llm.invoke(
        "You are a gift guide decision system. "
        f"User request: {state.gift_request}\nRequirements: {state.gift_requirements}\n\n"
        f"PRACTICAL: {state.practical_suggestion}\n"
        f"SENTIMENTAL: {state.sentimental_suggestion}\n"
        f"EXPERIENCE: {state.experience_suggestion}\n\n"
        "Read all three suggestions and decide whether the supplied budget calls for "
        "a budget-friendly or premium gift guide. Choose premium only when the budget "
        "in its stated currency comfortably supports higher-end gifts for this recipient "
        "and occasion; otherwise choose budget-friendly. Do not treat the same numeric "
        "amount as equivalent across currencies. If the budget or currency is missing "
        "or unclear, choose budget-friendly and explain the uncertainty. "
        "There is no fixed price threshold in this assignment; explain your judgment. "
        "Reply ONLY with valid JSON containing a boolean needs_premium_guide and "
        'a string reason, for example: {"needs_premium_guide": false, "reason": "Budget favors affordable options."}'
    )
    try:
        result = json.loads(response.content)
        needs_premium = result["needs_premium_guide"]
        reason = result["reason"]
        if not isinstance(needs_premium, bool) or not isinstance(reason, str):
            raise ValueError("Invalid decision types")
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        needs_premium = False
        reason = "Could not parse decision, defaulting to a budget-friendly gift guide."

    return {
        "needs_premium_guide": needs_premium,
        "guide_reason": reason,
        "messages": [f"[choose_gift_guide] premium_guide={needs_premium}"]
    }


def budget_gift_guide(state: GiftState) -> dict:
    response = llm.invoke(
        "You are a friendly gift adviser creating a budget-friendly gift guide. "
        f"User request: {state.gift_request}\nRequirements: {state.gift_requirements}\n"
        f"Decision reason: {state.guide_reason}\n\n"
        f"PRACTICAL: {state.practical_suggestion}\n"
        f"SENTIMENTAL: {state.sentimental_suggestion}\n"
        f"EXPERIENCE: {state.experience_suggestion}\n\n"
        "Present these three suggestions as separate gift alternatives, emphasizing "
        "value, thoughtfulness, and affordable personalization. Each alternative must "
        "fit the user's maximum budget; do not require buying all three. Revise any "
        "over-budget suggestion. For each, include why it fits and an estimated total "
        "cost in the supplied currency. Label prices as estimates, with no claims of "
        "live prices or availability. If budget or currency is missing, ask for it and "
        "avoid numeric prices. Finish with your best pick and a short reason. "
        "Use a numbered list and simple English."
    )
    return {
        "final_suggestion": f"BUDGET-FRIENDLY GIFT GUIDE\n{'='*45}\n{response.content}",
        "messages": ["[budget_gift_guide] Generated budget-friendly guide"]
    }


def premium_gift_guide(state: GiftState) -> dict:
    response = llm.invoke(
        "You are a thoughtful gift adviser creating a premium gift guide. "
        f"User request: {state.gift_request}\nRequirements: {state.gift_requirements}\n"
        f"Decision reason: {state.guide_reason}\n\n"
        f"PRACTICAL: {state.practical_suggestion}\n"
        f"SENTIMENTAL: {state.sentimental_suggestion}\n"
        f"EXPERIENCE: {state.experience_suggestion}\n\n"
        "Present these three suggestions as separate premium gift alternatives, "
        "emphasizing quality, meaningful personalization, or a special experience. "
        "Each alternative must stay within the user's maximum budget; do not require "
        "buying all three. Revise any over-budget suggestion. Include why each fits "
        "and its estimated total cost in the supplied currency. Label prices as "
        "estimates, with no claims of live prices or availability. Finish with your "
        "best pick and a short reason. Use a numbered list and simple English."
    )
    return {
        "final_suggestion": f"PREMIUM GIFT GUIDE\n{'='*45}\n{response.content}",
        "messages": ["[premium_gift_guide] Generated premium guide"]
    }


def route_after_decision(state: GiftState) -> str:
    if state.needs_premium_guide:
        return "premium"
    else:
        return "budget"


graph = StateGraph(GiftState)

graph.add_node("understand_gift_requirements", understand_gift_requirements)
graph.add_node("suggest_practical_gift", suggest_practical_gift)
graph.add_node("suggest_sentimental_gift", suggest_sentimental_gift)
graph.add_node("suggest_experience_gift", suggest_experience_gift)
graph.add_node("choose_gift_guide", choose_gift_guide)
graph.add_node("budget_gift_guide", budget_gift_guide)
graph.add_node("premium_gift_guide", premium_gift_guide)

graph.add_edge(START, "understand_gift_requirements")

graph.add_edge("understand_gift_requirements", "suggest_practical_gift")
graph.add_edge("understand_gift_requirements", "suggest_sentimental_gift")
graph.add_edge("understand_gift_requirements", "suggest_experience_gift")

graph.add_edge(
    ["suggest_practical_gift", "suggest_sentimental_gift", "suggest_experience_gift"],
    "choose_gift_guide",
)

graph.add_conditional_edges(
    "choose_gift_guide",
    route_after_decision,
    {
        "budget": "budget_gift_guide",
        "premium": "premium_gift_guide",
    }
)

graph.add_edge("budget_gift_guide", END)
graph.add_edge("premium_gift_guide", END)

app = graph.compile()


def run_gift_recommender(gift_request: str):
    print("=" * 55)
    print("  GIFT RECOMMENDER GRAPH")
    print(f"  You said: \"{gift_request}\"")
    print("=" * 55)

    result = app.invoke({
        "gift_request": gift_request,
        "messages": [],
    })

    print("\n" + "=" * 55)
    print("  YOUR PERSONALIZED GIFT GUIDE")
    print("=" * 55)
    print(f"\n{result['final_suggestion']}")

    print("\n" + "-" * 55)
    print("  MESSAGE LOG")
    print("-" * 55)
    for msg in result["messages"]:
        print(f"  {msg}")

    return result


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  GIFT RECOMMENDER GRAPH")
    print("=" * 55)
    print("\n  Describe the recipient, their interests, the occasion,")
    print("  and your maximum budget with currency (for example, INR 2000).")
    print("  Type 'quit' to exit.\n")

    while True:
        gift_request = input("  Your gift request > ").strip()

        if gift_request.lower() in ("quit", "exit", "q"):
            print("\n  Happy gifting. Goodbye!\n")
            break

        if not gift_request:
            continue

        run_gift_recommender(gift_request)
        print("\n")
