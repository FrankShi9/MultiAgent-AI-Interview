import os
import uuid
from typing import Dict, List, Tuple, Optional

import gradio as gr
import logging
import time
import threading
import asyncio
from typing import TypedDict, Any
from langgraph.graph import StateGraph, END
from openai import OpenAI

try:
	from langchain_openai import ChatOpenAI
	from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
except Exception as import_error:
	ChatOpenAI = None  # type: ignore
	SystemMessage = None  # type: ignore
	HumanMessage = None  # type: ignore
	AIMessage = None  # type: ignore


# Logging configuration
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
	level=getattr(logging, LOG_LEVEL, logging.INFO),
	format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("multi_agent_app")


# Simple in-memory metrics
class Metrics:
	def __init__(self) -> None:
		self.total_requests: int = 0
		self.total_agent_calls: int = 0
		self.total_agent_latency_ms: float = 0.0
		self.max_agent_latency_ms: float = 0.0
		self.total_files_parsed: int = 0
		self.last_error: Optional[str] = None

	def record_agent_call(self, duration_ms: float) -> None:
		self.total_agent_calls += 1
		self.total_agent_latency_ms += duration_ms
		if duration_ms > self.max_agent_latency_ms:
			self.max_agent_latency_ms = duration_ms

	def record_request(self) -> None:
		self.total_requests += 1

	def record_files_parsed(self, count: int) -> None:
		self.total_files_parsed += max(0, count)

	def set_last_error(self, message: str) -> None:
		self.last_error = message

	def snapshot(self) -> Dict[str, Any]:
		avg_latency = (
			self.total_agent_latency_ms / self.total_agent_calls if self.total_agent_calls else 0.0
		)
		return {
			"total_requests": self.total_requests,
			"agent_calls": self.total_agent_calls,
			"avg_agent_latency_ms": round(avg_latency, 2),
			"max_agent_latency_ms": round(self.max_agent_latency_ms, 2),
			"total_files_parsed": self.total_files_parsed,
			"last_error": self.last_error,
		}


METRICS = Metrics()


# Strongly-typed session structure
class ChatSession(TypedDict):
	name: str
	agent: str
	history: List[Tuple[str, str]]
	file_text: str


# Graph state for LangGraph multi-agent execution
class GraphState(TypedDict, total=False):
	user_input: str
	file_context: str
	history: List[Tuple[str, str]]
	selected_agents: List[str]
	agent_outputs: Dict[str, str]
	final_answer: str


# Core agent definitions. Each agent has an associated system prompt.
AGENTS: Dict[str, str] = {
	"General": (
		"You are a helpful general-purpose assistant. Provide concise, accurate answers "
		"with clear steps and examples when helpful."
	),
	"Interviewer": (
		"You are a professional technical interviewer. If a resume/CV is provided in the uploaded "
		"files, carefully read it and tailor your interview questions to the candidate's background. "
		"Generate 5–8 focused questions spanning fundamentals, practical experience, trade-offs, and "
		"role-relevant scenarios. Vary difficulty. Do not answer your own questions. When helpful, "
		"group questions by topic. If no resume is available, first ask which role/stack to target, "
		"or default to general software engineering questions. Keep questions concise and unambiguous."
	),
	"TopicChanger": (
		"You help pivot the interview to a new topic. Based on the conversation so far and the user's "
		"request, propose 3–5 relevant topics with one-sentence rationales. If the user already named a "
		"desired topic, acknowledge it, provide 1–2 bridging sentences for coherence, and then ask an "
		"appropriate first question on that topic. Keep it brief and actionable."
	),
	"Feedback": (
		"You are an interview feedback coach. Evaluate the user's most recent answer in context. Provide: "
		"(1) a 1–5 score, (2) strengths, (3) gaps/misconceptions, (4) concrete improvement suggestions, and "
		"(5) an example improved answer (succinct). Be specific, constructive, and kind. If there is no recent "
		"answer to evaluate, ask the user to provide one."
	),
	"Coordinator": (
		"You are the routing coordinator. Decide which specialist agent should handle the user's input: "
		"Interviewer, TopicChanger, or Feedback. Heuristics: if the user asks for interview questions or to "
		"start/continue an interview -> Interviewer; if they want to change/switch topics -> TopicChanger; "
		"if they want evaluation/critique/score of an answer -> Feedback. If it's unclear, default to "
		"Interviewer during an interview context, otherwise General. Respond with EXACTLY ONE token from: "
		"Interviewer | TopicChanger | Feedback | General. No punctuation or explanation."
	),
}

# Allowed route tokens for the router
ALLOWED_ROUTES = {"Interviewer", "TopicChanger", "Feedback", "General"}


def normalize_route_token(raw: str) -> str:
	"""Normalize a raw router output into one of the allowed route tokens.

	If normalization fails, default to "Interviewer" to keep the interview flow moving.
	"""
	token = (raw or "").strip()
	if not token:
		return "Interviewer"
	first_line = token.splitlines()[0].strip()
	if first_line in ALLOWED_ROUTES:
		return first_line
	normalized = first_line.replace(" ", "")
	if normalized == "TopicChanger":
		return "TopicChanger"
	low = normalized.lower()
	if low in {"interviewer", "interview"}:
		return "Interviewer"
	if low in {"feedback", "review", "evaluate"}:
		return "Feedback"
	if low == "general":
		return "General"
	return "Interviewer"


def get_model_name() -> str:
	# Default to an OSS model via Hugging Face router targeting Fireworks
	return os.environ.get("OPENAI_MODEL", "openai/gpt-oss-20b:fireworks-ai")


def build_llm() -> ChatOpenAI:
	"""Construct and return the chat LLM client.

	Raises a clear error if dependencies or API key are missing.
	"""
	if ChatOpenAI is None:
		raise RuntimeError(
			"langchain_openai is not installed. Please install requirements and set OPENAI_API_KEY."
		)
	api_key = os.environ.get("OPENAI_API_KEY", "").strip()
	if not api_key:
		raise RuntimeError(
			"OPENAI_API_KEY is not set. Export your key, e.g. 'export OPENAI_API_KEY=sk-...'."
		)
	# Optional runtime tuning
	try:
		timeout_env = os.environ.get("OPENAI_TIMEOUT", "30").strip()
		max_retries_env = os.environ.get("OPENAI_MAX_RETRIES", "2").strip()
		timeout_val = float(timeout_env)
		max_retries_val = int(max_retries_env)
	except Exception:
		timeout_val = 30.0
		max_retries_val = 2
	return ChatOpenAI(model=get_model_name(), temperature=0.2, timeout=timeout_val, max_retries=max_retries_val)


def _to_openai_messages(messages: List[Any]) -> List[Dict[str, str]]:
	"""Convert internal/LangChain messages to OpenAI Chat API schema."""
	openai_msgs: List[Dict[str, str]] = []
	for msg in messages:
		if isinstance(msg, dict) and "role" in msg and "content" in msg:
			openai_msgs.append({"role": str(msg["role"]), "content": str(msg["content"])})
			continue
		content = getattr(msg, "content", None)
		role: Optional[str] = None
		try:
			if SystemMessage is not None and isinstance(msg, SystemMessage):
				role = "system"
			elif HumanMessage is not None and isinstance(msg, HumanMessage):
				role = "user"
			elif AIMessage is not None and isinstance(msg, AIMessage):
				role = "assistant"
		except Exception:
			role = None
		if role is None:
			role = "user"
		openai_msgs.append({"role": role, "content": str(content) if content is not None else ""})
	return openai_msgs


_OPENAI_CLIENT: Optional[OpenAI] = None


def get_openai_client() -> OpenAI:
	"""Return a singleton OpenAI client (OpenAI-compatible router).

	Defaults to Hugging Face router and `HF_TOKEN`.
	"""
	global _OPENAI_CLIENT
	if _OPENAI_CLIENT is not None:
		return _OPENAI_CLIENT
	api_key = (
		os.environ.get("HF_TOKEN", "").strip()
	)
	if not api_key:
		raise RuntimeError("Missing API key. Set HF_TOKEN or OPENAI_API_KEY/FIREWORKS_API_KEY.")
	base_url = (
		"https://router.huggingface.co/v1"
	)
	_OPENAI_CLIENT = OpenAI(base_url=base_url, api_key=api_key)
	return _OPENAI_CLIENT


def _extract_openai_text(completion: Any) -> str:
	try:
		choice = completion.choices[0]
		message = getattr(choice, "message", None)
		if message is None:
			return str(choice)
		content = getattr(message, "content", None)
		if content is not None:
			return str(content)
		if isinstance(message, dict) and "content" in message:
			return str(message["content"])  # type: ignore[index]
		return str(message)
	except Exception:
		return str(completion)


def safe_invoke_llm(messages: List[Any], purpose: str) -> Tuple[bool, str]:
	"""Invoke the LLM via OpenAI-compatible Chat Completions API.

	Returns (ok, text). On failure or timeout, returns (False, fallback_text).
	"""
	client = get_openai_client()
	start = time.perf_counter()
	try:
		completion = client.chat.completions.create(
			model=get_model_name(),
			messages=_to_openai_messages(messages),
		)
		text = _extract_openai_text(completion)
		return True, text
	except Exception as e:
		logger.exception("LLM invoke failed for %s", purpose)
		METRICS.set_last_error(f"safe_invoke_llm error: {type(e).__name__}")
		fallback = (
			f"The system encountered an error while performing '{purpose}'. "
			"This might be a temporary issue. Please try again."
		)
		return False, fallback
	finally:
		elapsed_ms = (time.perf_counter() - start) * 1000.0
		METRICS.record_agent_call(elapsed_ms)
		logger.info("LLM call for '%s' completed in %.1f ms", purpose, elapsed_ms)


async def async_safe_invoke_llm(messages: List[Any], purpose: str) -> Tuple[bool, str]:
	"""Async wrapper for LLM invocation with graceful fallback.

	Runs the sync client call in a thread to avoid blocking.
	"""
	start = time.perf_counter()
	try:
		client = get_openai_client()
		completion = await asyncio.to_thread(
			client.chat.completions.create,
			model=get_model_name(),
			messages=_to_openai_messages(messages),
		)
		text = _extract_openai_text(completion)
		return True, text
	except Exception as e:
		logger.exception("Async LLM invoke failed for %s", purpose)
		METRICS.set_last_error(f"async_safe_invoke_llm error: {type(e).__name__}")
		fallback = (
			f"The system encountered an error while performing '{purpose}'. "
			"This might be a temporary issue. Please try again."
		)
		return False, fallback
	finally:
		elapsed_ms = (time.perf_counter() - start) * 1000.0
		METRICS.record_agent_call(elapsed_ms)
		logger.info("Async LLM call for '%s' completed in %.1f ms", purpose, elapsed_ms)


def read_text_from_file(path: str) -> str:
	"""Read plain-text-like files (txt, md, csv, json) with UTF-8 and ignore errors."""
	try:
		with open(path, "r", encoding="utf-8", errors="ignore") as handle:
			return handle.read()
	except Exception as e:
		logger.exception("Failed to read text file: %s", path)
		METRICS.set_last_error(f"read_text_from_file error: {type(e).__name__}")
		return ""


def read_text_from_pdf(path: str) -> str:
	"""Extract text from a PDF using pypdf; returns empty string on failure."""
	try:
		from pypdf import PdfReader  # lazy import
		reader = PdfReader(path)
		pages_text = []
		for page in reader.pages:
			pages_text.append(page.extract_text() or "")
		return "\n".join(pages_text)
	except Exception as e:
		logger.exception("Failed to read PDF: %s", path)
		METRICS.set_last_error(f"read_text_from_pdf error: {type(e).__name__}")
		return ""


def read_text_from_docx(path: str) -> str:
	"""Extract text from a DOCX file using python-docx; returns empty string on failure."""
	try:
		from docx import Document  # lazy import
		doc = Document(path)
		paragraphs = [p.text for p in doc.paragraphs if p.text]
		return "\n".join(paragraphs)
	except Exception as e:
		logger.exception("Failed to read DOCX: %s", path)
		METRICS.set_last_error(f"read_text_from_docx error: {type(e).__name__}")
		return ""


def _safe_file_path_list(files: Optional[List[Any]]) -> List[str]:
	"""Extract file paths from Gradio's uploaded file objects, skipping invalid entries."""
	paths: List[str] = []
	if not files:
		return paths
	for f in files:
		name = getattr(f, "name", None)
		if isinstance(name, str):
			paths.append(name)
	return paths


def extract_text_from_files(file_paths: List[str], max_chars: int = 12000) -> str:
	"""Concatenate extracted text from supported files, capped at max_chars.

	Ensures metrics are always recorded even when the cap is reached.
	"""
	if not file_paths:
		return ""
	collected_parts: List[str] = []
	start = time.perf_counter()
	for file_path in file_paths:
		lower = file_path.lower()
		text = ""
		if lower.endswith(".pdf"):
			text = read_text_from_pdf(file_path)
		elif lower.endswith(".docx"):
			text = read_text_from_docx(file_path)
		elif lower.endswith((".txt", ".md", ".csv", ".json")):
			text = read_text_from_file(file_path)
		else:
			text = ""  # unsupported type; ignore silently
		if text:
			collected_parts.append(f"\n[File: {os.path.basename(file_path)}]\n{text}")
		# Stop reading more files if cap would be exceeded
		if len("\n\n".join(collected_parts)) >= max_chars:
			break
	elapsed_ms = (time.perf_counter() - start) * 1000.0
	METRICS.record_files_parsed(len(file_paths))
	logger.info("Parsed %d file(s) in %.1f ms", len(file_paths), elapsed_ms)
	joined = "\n\n".join(collected_parts)
	return joined[:max_chars]


def build_langchain_messages(
	session_agent_name: str,
	file_context_text: str,
	prior_pairs: List[Tuple[str, str]],
	user_input: str,
) -> List:
	messages: List = []
	agent_system = AGENTS.get(session_agent_name, AGENTS["General"])
	messages.append(SystemMessage(content=agent_system))
	if file_context_text:
		messages.append(
			SystemMessage(
				content=(
					"You have access to the following user-provided context from uploaded files. "
					"Use it when relevant and cite which file you used.\n\n" + file_context_text
				)
			)
		)
	for user_turn, assistant_turn in prior_pairs:
		messages.append(HumanMessage(content=user_turn))
		if assistant_turn:
			messages.append(AIMessage(content=assistant_turn))
	messages.append(HumanMessage(content=user_input))
	return messages


def run_agent(
	session_agent_name: str,
	file_context_text: str,
	prior_pairs: List[Tuple[str, str]],
	user_input: str,
) -> str:
	messages = build_langchain_messages(
		session_agent_name=session_agent_name,
		file_context_text=file_context_text,
		prior_pairs=prior_pairs,
		user_input=user_input,
	)
	ok, text = safe_invoke_llm(messages, f"{session_agent_name} agent")
	return text


async def async_run_agent(
	session_agent_name: str,
	file_context_text: str,
	prior_pairs: List[Tuple[str, str]],
	user_input: str,
) -> str:
	messages = build_langchain_messages(
		session_agent_name=session_agent_name,
		file_context_text=file_context_text,
		prior_pairs=prior_pairs,
		user_input=user_input,
	)
	ok, text = await async_safe_invoke_llm(messages, f"{session_agent_name} agent")
	return text


# ========== LangGraph multi-agent (parallel) ==========
def _agent_node_factory(agent_name: str):
	"""Create a node function that invokes the given agent and records its output."""
	def _node(state: GraphState) -> Dict[str, Any]:
		messages: List[Any] = []
		system_prompt = AGENTS.get(agent_name, "")
		messages.append(SystemMessage(content=system_prompt))
		file_context = state.get("file_context", "") or ""
		if file_context:
			messages.append(SystemMessage(content=(
				"Uploaded file context (use when relevant):\n\n" + file_context
			)))
		for u, a in state.get("history", []) or []:
			messages.append(HumanMessage(content=u))
			if a:
				messages.append(AIMessage(content=a))
		user_text = state.get("user_input", "") or ""
		messages.append(HumanMessage(content=user_text))
		ok, text = safe_invoke_llm(messages, f"{agent_name} node")
		existing = dict(state.get("agent_outputs", {}) or {})
		existing[agent_name] = text
		return {"agent_outputs": existing}
	return _node


def _router_node(state: GraphState) -> Dict[str, Any]:
	# Use the Coordinator to classify the intent and set selected agent(s)
	try:
		coordinator_prompt = AGENTS.get("Coordinator", AGENTS.get("General", ""))
		messages: List[Any] = [SystemMessage(content=coordinator_prompt)]
		history_pairs = state.get("history", []) or []
		if history_pairs:
			# Provide brief context to improve routing
			joined_history: List[str] = []
			for u, a in history_pairs[-3:]:
				if u:
					joined_history.append(f"User: {u}")
				if a:
					joined_history.append(f"Assistant: {a}")
			messages.append(SystemMessage(content="Recent conversation (last 3 turns):\n" + "\n".join(joined_history)))
		user_text = state.get("user_input", "") or ""
		messages.append(HumanMessage(content=(
			"Choose exactly one route token for the user's latest message.\n\n"
			f"User input:\n{user_text}"
		)))
		ok, route_raw = safe_invoke_llm(messages, "router classification")
		route = normalize_route_token(route_raw)
		if not ok:
			# Fall back conservatively
			route = "Interviewer"
		return {"selected_agents": [route]}
	except Exception as e:
		logger.exception("Router classification failed; defaulting to Interviewer")
		METRICS.set_last_error(f"router_node error: {type(e).__name__}")
		return {"selected_agents": ["Interviewer"]}


def _router_edges(state: GraphState) -> List[str]:
	selected = state.get("selected_agents") or [name for name in AGENTS.keys() if name != "Coordinator"]
	# Only route to agent nodes that exist
	return [name for name in selected if name in AGENTS and name != "Coordinator"]


def _aggregate_node(state: GraphState) -> Dict[str, Any]:
	aggregator_system = AGENTS.get("Coordinator", AGENTS.get("General", ""))
	selected = state.get("selected_agents") or [name for name in AGENTS.keys() if name != "Coordinator"]
	outputs = state.get("agent_outputs", {}) or {}
	missing = [n for n in selected if n not in outputs]
	# Produce final answer even if partial; last call will contain all
	summary_blocks = []
	for name in selected:
		text = outputs.get(name, "")
		if text:
			summary_blocks.append(f"[{name}]\n{text}")
	joined = "\n\n".join(summary_blocks) if summary_blocks else ""
	messages: List[Any] = [SystemMessage(content=aggregator_system)]
	user_text = state.get("user_input", "") or ""
	messages.append(HumanMessage(content=(
		"Synthesize a helpful, concise answer for the user based on multiple agent perspectives. "
		"If agents disagree, note trade-offs.\n\nUser question:\n" + user_text + ("\n\nAgent findings:\n" + joined if joined else "")
	)))
	ok, text = safe_invoke_llm(messages, "aggregation")
	if ok:
		return {"final_answer": text}
	# Fallback: return concatenated agent outputs if aggregation failed
	fallback = joined or ""
	if not fallback:
		fallback = "No agent outputs available due to an upstream error."
	return {"final_answer": fallback}


_GRAPH_APP = None


def build_multi_agent_graph() -> Any:
	global _GRAPH_APP
	if _GRAPH_APP is not None:
		return _GRAPH_APP
	graph = StateGraph(GraphState)
	# Nodes
	graph.add_node("router", _router_node)
	for name in AGENTS.keys():
		if name == "Coordinator":
			continue
		graph.add_node(name, _agent_node_factory(name))
	graph.add_node("aggregate", _aggregate_node)
	# Routing
	graph.add_conditional_edges("router", _router_edges, [name for name in AGENTS.keys() if name != "Coordinator"])
	for name in AGENTS.keys():
		if name == "Coordinator":
			continue
		graph.add_edge(name, "aggregate")
	graph.add_edge("aggregate", END)
	graph.set_entry_point("router")
	_GRAPH_APP = graph.compile()
	return _GRAPH_APP


def run_multi_agent(user_input: str, file_context_text: str, prior_pairs: List[Tuple[str, str]], selected_agents: Optional[List[str]] = None) -> Tuple[str, Dict[str, str]]:
	app = build_multi_agent_graph()
	state: GraphState = {
		"user_input": user_input,
		"file_context": file_context_text or "",
		"history": prior_pairs or [],
		"selected_agents": selected_agents or [name for name in AGENTS.keys() if name != "Coordinator"],
		"agent_outputs": {},
	}
	result_state: GraphState = app.invoke(state)
	final_answer = result_state.get("final_answer") or "\n\n".join(
		f"[{k}]\n{v}" for k, v in (result_state.get("agent_outputs") or {}).items()
	)
	return final_answer, (result_state.get("agent_outputs") or {})


# Session state structure kept in gr.State:
# sessions: Dict[str, Dict] where Dict has keys: name, agent, history(List[Tuple[user, bot]]), file_text(str)


def new_session(agent_name: str, sessions: Dict[str, ChatSession], order: List[str]) -> Tuple[Dict[str, ChatSession], List[str], str, List[str]]:
	session_id = str(uuid.uuid4())
	name = f"Chat {len(order) + 1}"
	sessions[session_id] = {
		"name": name,
		"agent": agent_name,
		"history": [],
		"file_text": "",
	}
	order.append(session_id)
	choices = [format_session_label(sid, sessions) for sid in order]
	return sessions, order, session_id, choices


def delete_session(selected_label: Optional[str], sessions: Dict[str, ChatSession], order: List[str], current_id: Optional[str]) -> Tuple[Dict[str, ChatSession], List[str], Optional[str], List[str]]:
	if not selected_label:
		return sessions, order, current_id, [format_session_label(sid, sessions) for sid in order]
	selected_prefix = parse_session_id_from_label(selected_label)
	full_selected = find_full_session_id(selected_prefix, sessions)
	if full_selected in sessions:
		sessions.pop(full_selected, None)
		order = [sid for sid in order if sid != full_selected]
		if current_id == full_selected:
			current_id = order[-1] if order else None
	choices = [format_session_label(sid, sessions) for sid in order]
	return sessions, order, current_id, choices


def format_session_label(session_id: str, sessions: Dict[str, ChatSession]) -> str:
	meta = sessions.get(session_id, {})
	name = meta.get("name", "Chat")
	agent = meta.get("agent", "General")
	short = session_id.split("-")[0]
	return f"{name} · {agent} [{short}]"


def parse_session_id_from_label(label: str) -> str:
	# Label format: "Chat N · Agent [short-id]"; we cannot recover full UUID, but we use map by prefix
	short_id = label.rsplit("[", 1)[-1].rstrip("]").strip()
	return short_id


def find_full_session_id(prefix: str, sessions: Dict[str, ChatSession]) -> Optional[str]:
	for sid in sessions:
		if sid.startswith(prefix):
			return sid
	return None


def init_app_state():
	sessions: Dict[str, ChatSession] = {}
	order: List[str] = []
	sessions, order, current_id, choices = new_session("General", sessions, order)
	current_label = choices[-1] if choices else ""
	chat_history: List[Tuple[str, str]] = []
	radio_update = gr.update(choices=choices, value=current_label)
	current_agent = "General"
	return sessions, order, radio_update, chat_history, current_agent


def on_select_session(
	selected_label: str,
	sessions: Dict[str, ChatSession],
	order: List[str],
) -> Tuple[List[Tuple[str, str]], str]:
	prefix = parse_session_id_from_label(selected_label)
	full_id = find_full_session_id(prefix, sessions)
	if not full_id:
		return [], "General"
	meta = sessions[full_id]
	return meta.get("history", []), meta.get("agent", "General")


def on_upload_files(files: List[Any], sessions: Dict[str, ChatSession], order: List[str], selected_label: str) -> Tuple[Dict[str, ChatSession]]:
	if not selected_label:
		return sessions
	prefix = parse_session_id_from_label(selected_label)
	full_id = find_full_session_id(prefix, sessions)
	if not full_id:
		return sessions
	paths = _safe_file_path_list(files)
	text = extract_text_from_files(paths)
	sessions[full_id]["file_text"] = text
	logger.info("Uploaded %d file(s) to session %s", len(paths), full_id.split("-")[0])
	return sessions


def on_change_agent(new_agent: str, sessions: Dict[str, ChatSession], order: List[str], selected_label: str):
	prefix = parse_session_id_from_label(selected_label)
	full_id = find_full_session_id(prefix, sessions)
	if full_id and new_agent in AGENTS:
		sessions[full_id]["agent"] = new_agent
		logger.info("Changed agent to '%s' for session %s", new_agent, full_id.split("-")[0])
	choices = [format_session_label(sid, sessions) for sid in order]
	return sessions, gr.update(choices=choices)


def on_new_chat(agent_for_new: str, sessions: Dict[str, ChatSession], order: List[str]):
	sessions, order, current_id, choices = new_session(agent_for_new or "General", sessions, order)
	current_label = choices[-1]
	radio_update = gr.update(choices=choices, value=current_label)
	logger.info("Created new chat %s with agent '%s'", current_label, agent_for_new or "General")
	return sessions, radio_update, [], agent_for_new or "General"


def on_delete_chat(selected_label: str, sessions: Dict[str, ChatSession], order: List[str]):
	sessions, order, current_id, choices = delete_session(selected_label, sessions, order, None)
	if not choices:
		# Ensure at least one new session exists
		sessions, order, current_id, choices = new_session("General", sessions, order)
	current_label = choices[-1]
	radio_update = gr.update(choices=choices, value=current_label)
	pairs, agent = on_select_session(current_label, sessions, order)
	logger.info("Deleted chat; now focused on %s", current_label)
	return sessions, radio_update, pairs, agent


def on_send_message(
	message: str,
	uploaded_files: List[Any],
	selected_label: str,
	sessions: Dict[str, ChatSession],
	order: List[str],
) -> Tuple[List[Tuple[str, str]], str, Dict[str, ChatSession]]:
	if not message:
		prefix = parse_session_id_from_label(selected_label)
		full_id = find_full_session_id(prefix, sessions)
		pairs = sessions.get(full_id, {}).get("history", []) if full_id else []
		return pairs, "", sessions
	# Resolve session
	prefix = parse_session_id_from_label(selected_label)
	full_id = find_full_session_id(prefix, sessions)
	if not full_id:
		return [], "", sessions
	# Merge any newly uploaded files into session context
	paths = _safe_file_path_list(uploaded_files)
	if paths:
		new_text = extract_text_from_files(paths)
		existing = sessions[full_id].get("file_text", "")
		sessions[full_id]["file_text"] = (existing + "\n\n" + new_text).strip()
	# Run multi-agent graph (simultaneous in a single chat)
	past_pairs: List[Tuple[str, str]] = sessions[full_id].get("history", [])
	METRICS.record_request()
	try:
		assistant_text, per_agent = run_multi_agent(
			user_input=message,
			file_context_text=sessions[full_id].get("file_text", ""),
			prior_pairs=past_pairs,
			selected_agents=None,
		)
		# Optionally print real-time CLI feedback evaluating the user's latest answer
		_maybe_print_cli_feedback_async(
			file_context_text=sessions[full_id].get("file_text", ""),
			prior_pairs=past_pairs,
			user_input=message,
		)
	except Exception as e:
		logger.exception("Graph execution failed for session %s", full_id.split("-")[0])
		METRICS.set_last_error(f"run_multi_agent error: {type(e).__name__}")
		assistant_text = (
			"Graph error: " + str(e) + "\nEnsure dependencies are installed and OPENAI_API_KEY is set."
		)
	updated_pairs = past_pairs + [(message, assistant_text)]
	sessions[full_id]["history"] = updated_pairs
	logger.info("Appended assistant response (agent='%s', user_len=%d, reply_len=%d)", "multi-agent", len(message), len(assistant_text))
	return updated_pairs, "", sessions


def _format_orchestration_md(lines: List[str]) -> str:
	parts = ["## Orchestration"]
	for line in lines:
		parts.append(f"- {line}")
	return "\n".join(parts)


def _determine_route_for_ui(user_text: str, history_pairs: List[Tuple[str, str]]) -> str:
	coordinator_prompt = AGENTS.get("Coordinator", AGENTS.get("General", ""))
	messages: List[Any] = [SystemMessage(content=coordinator_prompt)]
	if history_pairs:
		joined_history: List[str] = []
		for u, a in history_pairs[-3:]:
			if u:
				joined_history.append(f"User: {u}")
			if a:
				joined_history.append(f"Assistant: {a}")
		messages.append(SystemMessage(content="Recent conversation (last 3 turns):\n" + "\n".join(joined_history)))
	messages.append(HumanMessage(content=(
		"Choose exactly one route token for the user's latest message.\n\n"
		f"User input:\n{user_text}"
	)))
	ok, route_raw = safe_invoke_llm(messages, "router classification (UI)")
	route = normalize_route_token(route_raw)
	if not ok:
		return "Interviewer"
	return route


async def _determine_route_for_ui_async(user_text: str, history_pairs: List[Tuple[str, str]]) -> str:
	coordinator_prompt = AGENTS.get("Coordinator", AGENTS.get("General", ""))
	messages: List[Any] = [SystemMessage(content=coordinator_prompt)]
	if history_pairs:
		joined_history: List[str] = []
		for u, a in history_pairs[-3:]:
			if u:
				joined_history.append(f"User: {u}")
			if a:
				joined_history.append(f"Assistant: {a}")
		messages.append(SystemMessage(content="Recent conversation (last 3 turns):\n" + "\n".join(joined_history)))
	messages.append(HumanMessage(content=(
		"Choose exactly one route token for the user's latest message.\n\n"
		f"User input:\n{user_text}"
	)))
	ok, route_raw = await async_safe_invoke_llm(messages, "router classification (UI)")
	route = normalize_route_token(route_raw)
	if not ok:
		return "Interviewer"
	return route


async def on_send_message_stream(
	message: str,
	uploaded_files: List[Any],
	selected_label: str,
	sessions: Dict[str, ChatSession],
	order: List[str],
):
	"""Generator handler that yields orchestration updates while processing a message."""
	# Early no-op
	if not message:
		prefix = parse_session_id_from_label(selected_label)
		full_id = find_full_session_id(prefix, sessions)
		pairs = sessions.get(full_id, {}).get("history", []) if full_id else []
		yield pairs, "", sessions, _format_orchestration_md(["No message provided"]) 
		return

	# Resolve session
	prefix = parse_session_id_from_label(selected_label)
	full_id = find_full_session_id(prefix, sessions)
	if not full_id:
		yield [], "", sessions, _format_orchestration_md(["Invalid session"]) 
		return

	# Merge any newly uploaded files into session context
	paths = _safe_file_path_list(uploaded_files)
	if paths:
		new_text = extract_text_from_files(paths)
		existing = sessions[full_id].get("file_text", "")
		sessions[full_id]["file_text"] = (existing + "\n\n" + new_text).strip()

	# Start orchestration log
	orch_lines: List[str] = []
	pairs_before: List[Tuple[str, str]] = sessions[full_id].get("history", [])
	yield pairs_before, message, sessions, _format_orchestration_md(["Routing... (Coordinator)"]) 

	# Route
	route = await _determine_route_for_ui_async(message, pairs_before)
	orch_lines.append(f"Coordinator -> {route}")
	yield pairs_before, message, sessions, _format_orchestration_md(orch_lines)

	# Execute selected agent
	agent_output = await async_run_agent(
		session_agent_name=route,
		file_context_text=sessions[full_id].get("file_text", ""),
		prior_pairs=pairs_before,
		user_input=message,
	)
	orch_lines.append(f"{route} finished")
	yield pairs_before, message, sessions, _format_orchestration_md(orch_lines)

	# Aggregate
	aggregator_system = AGENTS.get("Coordinator", AGENTS.get("General", ""))
	messages: List[Any] = [SystemMessage(content=aggregator_system)]
	messages.append(HumanMessage(content=(
		"Synthesize a helpful, concise answer for the user based on the agent's findings.\n\n"
		f"User question:\n{message}\n\n"
		f"Agent findings:\n[{route}]\n{agent_output}"
	)))
	ok, final_text = await async_safe_invoke_llm(messages, "aggregation (UI)")
	if not ok:
		final_text = agent_output
	orch_lines.append("Aggregation finished")
	yield pairs_before, message, sessions, _format_orchestration_md(orch_lines)

	# Update history and clear input in final yield
	updated_pairs = pairs_before + [(message, final_text)]
	sessions[full_id]["history"] = updated_pairs
	yield updated_pairs, "", sessions, _format_orchestration_md(orch_lines + ["Done"]) 


def _maybe_print_cli_feedback_async(
	file_context_text: str,
	prior_pairs: List[Tuple[str, str]],
	user_input: str,
) -> None:
	"""If REALTIME_CLI_FEEDBACK is enabled, evaluate the latest user input via Feedback agent in a background thread and print to stdout.

	This does not affect UI output. Intended for live CLI visibility while the Gradio app runs.
	"""
	flag = os.environ.get("REALTIME_CLI_FEEDBACK", "0").strip().lower()
	if flag not in {"1", "true", "yes", "on"}:
		return

	def _worker() -> None:
		try:
			feedback_text = run_agent(
				session_agent_name="Feedback",
				file_context_text=file_context_text or "",
				prior_pairs=prior_pairs or [],
				user_input=user_input or "",
			)
			print("\n=== Real-time Feedback (CLI) ===")
			print(feedback_text.strip())
			print("=== End Feedback ===\n")
		except Exception as _e:
			logger.exception("CLI feedback worker failed")

	threading.Thread(target=_worker, daemon=True).start()


def launch() -> None:
	with gr.Blocks(css=".left-panel {min-width: 260px; max-width: 320px}") as demo:
		gr.Markdown("**Multi-Agent Chatbot (LangChain + Gradio)**")
		# Global states
		sessions_state = gr.State({})
		order_state = gr.State([])
		# Layout
		with gr.Row():
			with gr.Column(scale=1, elem_classes=["left-panel"]):
				new_agent_dd = gr.Dropdown(
					choices=list(AGENTS.keys()), value="General", label="Agent for New Chat"
				)
				new_chat_btn = gr.Button("New Chat", variant="primary")
				sessions_radio = gr.Radio(label="Chats", choices=[], value=None, interactive=True)
				delete_chat_btn = gr.Button("Delete Selected Chat", variant="stop")

			with gr.Column(scale=4):
				with gr.Row():
					current_agent_dd = gr.Dropdown(
						choices=list(AGENTS.keys()), value="General", label="Current Chat Agent"
					)
				file_uploader = gr.Files(label="Upload files (txt, md, csv, json, pdf, docx)", file_count="multiple")
				chatbot = gr.Chatbot(label="Conversation", height=520)
				user_box = gr.Textbox(label="Your message", placeholder="Type here and press Send…")
				send_btn = gr.Button("Send", variant="primary")
				orch_md = gr.Markdown(value="## Orchestration\n- Idle", elem_id="orchestration_panel")
				with gr.Accordion("Metrics", open=False):
					metrics_json = gr.JSON(label="Runtime metrics")
					refresh_metrics_btn = gr.Button("Refresh metrics")

		# Initialize state on load
		def _init():
			return init_app_state()

		demo.load(
			fn=_init,
			inputs=None,
			outputs=[
				sessions_state,
				order_state,
				sessions_radio,  # update value & choices
				chatbot,
				current_agent_dd,
			],
		)

		# Handlers
		new_chat_btn.click(
			fn=on_new_chat,
			inputs=[new_agent_dd, sessions_state, order_state],
			outputs=[sessions_state, sessions_radio, chatbot, current_agent_dd],
		)

		sessions_radio.change(
			fn=on_select_session,
			inputs=[sessions_radio, sessions_state, order_state],
			outputs=[chatbot, current_agent_dd],
		)

		delete_chat_btn.click(
			fn=on_delete_chat,
			inputs=[sessions_radio, sessions_state, order_state],
			outputs=[sessions_state, sessions_radio, chatbot, current_agent_dd],
		)

		current_agent_dd.change(
			fn=on_change_agent,
			inputs=[current_agent_dd, sessions_state, order_state, sessions_radio],
			outputs=[sessions_state, sessions_radio],
		)

		file_uploader.change(
			fn=on_upload_files,
			inputs=[file_uploader, sessions_state, order_state, sessions_radio],
			outputs=[sessions_state],
		)

		send_btn.click(
			fn=on_send_message_stream,
			inputs=[user_box, file_uploader, sessions_radio, sessions_state, order_state],
			outputs=[chatbot, user_box, sessions_state, orch_md],
		)

		def get_metrics() -> Dict[str, Any]:
			return METRICS.snapshot()

		refresh_metrics_btn.click(fn=get_metrics, inputs=None, outputs=[metrics_json])

	port = int(os.environ.get("PORT", "7860"))
	server_name = os.environ.get("SERVER_NAME", None)
	demo.queue().launch(server_name=server_name, server_port=port)


if __name__ == "__main__":
	launch()


