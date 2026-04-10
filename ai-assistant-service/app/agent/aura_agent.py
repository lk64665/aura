# app/agent/aura_agent.py
# ============================================================
#  Aura — Financial Operations Agent (LangGraph ReAct)
#
#  Architecture: LangGraph StateGraph
#  ─────────────────────────────────
#  State Machine:
#
#    START
#      │
#      ▼
#  [route_intent] ──── GST Question ──▶ [rag_node]
#      │                                      │
#      │ Financial/Tool Task                  │
#      ▼                                      │
#  [agent_node] ──── tool needed ──▶ [tools_node]
#      │    ◀────── loop ────────────────────┘
#      │
#      ▼
#  [safety_check] ──── payment ──▶ [confirmation_node]
#      │                                  │
#      │ non-payment                     confirmed?
#      ▼                           yes ──▶ [execute_payment]
#    END                           no  ──▶ END (abort)
#
#  Key design: Payment confirmations are intercepted at the
#  graph level — the agent CANNOT skip the confirmation node.
# ============================================================
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, Literal, Optional, Sequence, TypedDict

from langchain_core.messages import (
    AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.config.settings import get_settings
from app.prompts.prompt_library import PromptLibrary
from app.tools.aura_tools import get_all_tools

logger   = logging.getLogger(__name__)
settings = get_settings()


# ── Agent State ───────────────────────────────────────────────

class AgentState(TypedDict):
    """Full state passed between LangGraph nodes."""
    messages:          Annotated[list[BaseMessage], add_messages]
    msme_id:           str
    session_id:        str
    intent:            str           # "gst_question" | "financial_task" | "general"
    pending_payment:   Optional[dict]  # payment details awaiting confirmation
    awaiting_confirm:  bool
    tool_results:      list[dict]
    error:             Optional[str]
    iteration_count:   int


# ── Intent classifier (lightweight, fast) ─────────────────────

INTENT_PATTERNS = {
    "gst_question": [
        "gst", "gstin", "cgst", "igst", "sgst", "itc", "input tax credit",
        "gstr", "filing", "return", "invoice", "e-invoice", "hsn", "sac",
        "exemption", "nil rated", "composition scheme", "reverse charge",
        "penalty", "interest on gst", "place of supply", "e-way bill",
        "annual return", "audit", "assessment", "appeal",
    ],
    "payment_task": [
        "pay", "payment", "bill", "electricity", "water", "gas", "telephone",
        "internet", "insurance premium", "rent", "salary", "dues", "outstanding",
        "clear", "settle", "transfer money", "send money",
    ],
    "account_task": [
        "balance", "account", "credit score", "working capital", "limit",
        "credit limit", "score", "statement", "transaction history",
    ],
}

def classify_intent(message: str) -> str:
    """Fast keyword-based intent classification."""
    msg_lower = message.lower()

    for intent, keywords in INTENT_PATTERNS.items():
        if any(kw in msg_lower for kw in keywords):
            return intent

    return "general"


# ── Graph node functions ──────────────────────────────────────

def route_intent_node(state: AgentState) -> AgentState:
    """
    Classifies user intent to route to the appropriate subgraph.
    This runs BEFORE any LLM call, saving tokens for simple routing.
    """
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None
    )
    intent = "general"
    if last_human:
        intent = classify_intent(last_human.content)

    logger.info(f"[AGENT] Intent classified: '{intent}' | session={state['session_id']}")
    return {**state, "intent": intent, "iteration_count": state.get("iteration_count", 0)}


def build_agent_node(llm_with_tools: ChatOpenAI):
    """Factory: creates the main ReAct agent node."""

    async def agent_node(state: AgentState) -> AgentState:
        """
        Core ReAct reasoning node.
        Decides which tool to call (or responds directly).
        """
        iteration = state.get("iteration_count", 0)

        # Guard against infinite loops
        if iteration >= settings.AGENT_MAX_ITERATIONS:
            logger.warning(f"[AGENT] Max iterations reached | session={state['session_id']}")
            return {
                **state,
                "messages": state["messages"] + [AIMessage(
                    content="I've reached the maximum number of steps. "
                            "Please rephrase your request or contact support."
                )],
                "error": "max_iterations_exceeded",
            }

        # Build system message with current context
        system_content = PromptLibrary.agent.messages[0].prompt.template.format(
            msme_id=state["msme_id"],
            session_id=state["session_id"],
            current_datetime=datetime.now().strftime("%d %B %Y, %I:%M %p IST"),
        )

        # Inject system message at head of conversation
        messages_with_system = [
            SystemMessage(content=system_content),
            *state["messages"],
        ]

        response = await llm_with_tools.ainvoke(messages_with_system)
        logger.debug(f"[AGENT] LLM response type: {type(response).__name__} | "
                     f"tool_calls={len(getattr(response, 'tool_calls', []))}")

        return {
            **state,
            "messages": state["messages"] + [response],
            "iteration_count": iteration + 1,
        }

    return agent_node


def safety_check_node(state: AgentState) -> AgentState:
    """
    Intercepts payment tool calls and extracts payment details
    for explicit confirmation before execution.

    This node runs AFTER the agent decides to pay but BEFORE the tool executes.
    It's the financial safety firewall.
    """
    messages = state["messages"]
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)

    if not last_ai or not hasattr(last_ai, "tool_calls"):
        return state

    payment_tool_calls = [
        tc for tc in (last_ai.tool_calls or [])
        if tc.get("name") == "initiate_upi_payment"
    ]

    if payment_tool_calls:
        payment_args = payment_tool_calls[0].get("args", {})
        return {
            **state,
            "pending_payment": payment_args,
            "awaiting_confirm": True,
        }

    return {**state, "awaiting_confirm": False}


def build_confirmation_node():
    """Handles the payment confirmation gate."""

    async def confirmation_node(state: AgentState) -> AgentState:
        """
        Shows payment details and waits for explicit confirmation.
        Parses the user's last message for confirmation intent.
        """
        if not state.get("pending_payment"):
            return state

        last_human = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            None
        )

        # Check if this is a confirmation response (second pass)
        if state.get("awaiting_confirm") and last_human:
            user_text = last_human.content.lower().strip()
            confirm_words = {"confirm", "yes", "proceed", "ok", "okay", "go ahead", "haan", "ha"}
            cancel_words  = {"cancel", "no", "stop", "abort", "nahi", "nope", "don't"}

            if any(w in user_text for w in cancel_words):
                return {
                    **state,
                    "awaiting_confirm": False,
                    "pending_payment":  None,
                    "messages": state["messages"] + [AIMessage(
                        content="✅ Payment cancelled as requested. No money has been deducted from your account."
                    )],
                }

            if any(w in user_text for w in confirm_words):
                # User confirmed — allow payment to proceed
                return {**state, "awaiting_confirm": False}

        # First pass — show confirmation prompt
        if state.get("pending_payment"):
            p = state["pending_payment"]
            confirm_msg = PromptLibrary.format_payment_confirmation(
                payee_name=p.get("description", "Biller"),
                bill_type=p.get("description", "Bill Payment"),
                amount=p.get("amount_inr", 0),
                account_number=p.get("payee_upi_id", ""),
                consumer_id=p.get("idempotency_key", "N/A"),
                due_date="As per bill",
                payer_upi_id=f"{state['msme_id']}@aura",
            )
            return {
                **state,
                "awaiting_confirm": True,
                "messages": state["messages"] + [AIMessage(content=confirm_msg)],
            }

        return state

    return confirmation_node


def build_rag_node():
    """RAG node for GST questions — short-circuits the tool agent."""

    async def rag_node(state: AgentState) -> AgentState:
        """Delegates GST questions directly to the RAG pipeline."""
        from app.rag.rag_pipeline import get_rag_pipeline

        last_human = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            None
        )
        if not last_human:
            return state

        pipeline = get_rag_pipeline()
        result   = await pipeline.query(
            question=last_human.content,
            session_id=state["session_id"],
        )

        response_content = result["answer"]

        # Append source citations
        if result["sources"]:
            source_lines = "\n".join([
                f"• {s.get('act', '')} {s.get('section', '')} — {s.get('source', '')} (p.{s.get('page', '?')})"
                for s in result["sources"][:3]
            ])
            response_content += f"\n\n**Sources consulted:**\n{source_lines}"

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=response_content)],
        }

    return rag_node


# ── Edge routing functions ─────────────────────────────────────

def route_after_intent(state: AgentState) -> Literal["rag_node", "agent_node"]:
    """Route GST questions to RAG, everything else to agent."""
    return "rag_node" if state["intent"] == "gst_question" else "agent_node"


def route_after_agent(state: AgentState) -> Literal["tools_node", "safety_check", "end"]:
    """Decide: execute tools, safety check, or finish."""
    messages = state["messages"]
    last_ai  = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)

    if not last_ai:
        return "end"

    tool_calls = getattr(last_ai, "tool_calls", []) or []
    if not tool_calls:
        return "end"

    # Any payment call goes through safety check first
    has_payment = any(tc.get("name") == "initiate_upi_payment" for tc in tool_calls)
    if has_payment:
        return "safety_check"

    return "tools_node"


def route_after_safety(state: AgentState) -> Literal["confirmation_node", "tools_node"]:
    """Payment detected — route to confirmation gate."""
    return "confirmation_node" if state.get("pending_payment") else "tools_node"


def route_after_confirmation(state: AgentState) -> Literal["tools_node", "end"]:
    """After confirmation: proceed to payment or end (cancelled)."""
    # If still awaiting confirm, the agent needs another user turn → end this graph run
    if state.get("awaiting_confirm"):
        return "end"
    # If pending payment cleared (cancelled), end
    if not state.get("pending_payment"):
        return "end"
    # Confirmed → execute
    return "tools_node"


# ── Graph builder ─────────────────────────────────────────────

def build_agent_graph() -> StateGraph:
    """
    Constructs the full LangGraph StateGraph for the Aura agent.
    """
    # LLM with tools bound
    all_tools = get_all_tools()
    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        temperature=0.0,
        openai_api_key=settings.OPENAI_API_KEY,
        request_timeout=settings.AGENT_TIMEOUT_SECONDS,
    )
    llm_with_tools = llm.bind_tools(all_tools)

    # Build graph
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("route_intent",      route_intent_node)
    graph.add_node("agent_node",        build_agent_node(llm_with_tools))
    graph.add_node("tools_node",        ToolNode(all_tools))
    graph.add_node("safety_check",      safety_check_node)
    graph.add_node("confirmation_node", build_confirmation_node())
    graph.add_node("rag_node",          build_rag_node())

    # Edges
    graph.add_edge(START, "route_intent")
    graph.add_conditional_edges("route_intent",    route_after_intent)
    graph.add_conditional_edges("agent_node",      route_after_agent)
    graph.add_conditional_edges("safety_check",    route_after_safety)
    graph.add_conditional_edges("confirmation_node", route_after_confirmation)
    graph.add_edge("tools_node",  "agent_node")  # ReAct loop
    graph.add_edge("rag_node",    END)

    return graph.compile()


# ── Agent runner ──────────────────────────────────────────────

@dataclass
class AuraAgentRunner:
    """High-level interface for running the Aura agent."""
    _graph: Any = field(default=None, repr=False)

    def __post_init__(self):
        self._graph = build_agent_graph()
        logger.info("Aura agent graph compiled and ready")

    async def run(
        self,
        user_message: str,
        msme_id: str,
        session_id: str,
        prior_messages: list[BaseMessage] | None = None,
    ) -> dict:
        """
        Run one turn of the agent.

        Returns:
          {
            response: str,
            tool_calls_made: list[str],
            awaiting_confirmation: bool,
            session_id: str,
          }
        """
        initial_state: AgentState = {
            "messages":         (prior_messages or []) + [HumanMessage(content=user_message)],
            "msme_id":          msme_id,
            "session_id":       session_id,
            "intent":           "general",
            "pending_payment":  None,
            "awaiting_confirm": False,
            "tool_results":     [],
            "error":            None,
            "iteration_count":  0,
        }

        final_state = await self._graph.ainvoke(
            initial_state,
            config={"recursion_limit": settings.AGENT_MAX_ITERATIONS * 2},
        )

        # Extract final AI response
        final_ai = next(
            (m for m in reversed(final_state["messages"]) if isinstance(m, AIMessage)),
            None
        )
        response = final_ai.content if final_ai else "I was unable to process your request."

        # Extract tool calls made during this run
        tool_calls_made = [
            tc.get("name", "")
            for m in final_state["messages"]
            if isinstance(m, AIMessage)
            for tc in (getattr(m, "tool_calls", []) or [])
        ]

        return {
            "response":              response,
            "tool_calls_made":       list(set(tool_calls_made)),
            "awaiting_confirmation": final_state.get("awaiting_confirm", False),
            "pending_payment":       final_state.get("pending_payment"),
            "session_id":            session_id,
            "intent":                final_state.get("intent", "general"),
            "iteration_count":       final_state.get("iteration_count", 0),
        }


# ── Singleton ──────────────────────────────────────────────────

_agent_runner: Optional[AuraAgentRunner] = None

def get_agent_runner() -> AuraAgentRunner:
    global _agent_runner
    if _agent_runner is None:
        _agent_runner = AuraAgentRunner()
    return _agent_runner
