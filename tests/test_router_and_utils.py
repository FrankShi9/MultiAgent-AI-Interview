import builtins
import types

import importlib


def import_app():
	# Import the backend app module fresh each time to avoid cached graph
	module_name = "backend.app"
	if module_name in list(importlib.sys.modules.keys()):
		importlib.sys.modules.pop(module_name)
	return importlib.import_module(module_name)


def test_normalize_route_token_exact():
	app = import_app()
	assert app.normalize_route_token("Interviewer") == "Interviewer"
	assert app.normalize_route_token("TopicChanger") == "TopicChanger"
	assert app.normalize_route_token("Feedback") == "Feedback"
	assert app.normalize_route_token("General") == "General"


def test_normalize_route_token_fuzzy():
	app = import_app()
	assert app.normalize_route_token(" interview ") == "Interviewer"
	assert app.normalize_route_token("FEEDBACK") == "Feedback"
	assert app.normalize_route_token("topic changer") == "TopicChanger"
	assert app.normalize_route_token("GENERAL notes") == "General"


def test_extract_text_from_files_empty_list_returns_empty_string(tmp_path):
	app = import_app()
	assert app.extract_text_from_files([]) == ""


def test_extract_text_from_files_reads_txt(tmp_path):
	app = import_app()
	file_path = tmp_path / "sample.txt"
	file_path.write_text("hello world", encoding="utf-8")
	text = app.extract_text_from_files([str(file_path)])
	assert "hello world" in text
	assert "[File: sample.txt]" in text


def test_build_langchain_messages_includes_context_and_history(monkeypatch):
	app = import_app()

	# Guard if langchain classes are missing in testing env
	if app.SystemMessage is None or app.HumanMessage is None or app.AIMessage is None:
		return

	messages = app.build_langchain_messages(
		session_agent_name="General",
		file_context_text="CTX",
		prior_pairs=[("U1", "A1"), ("U2", "A2")],
		user_input="U3",
	)
	# Expect: 1 system (agent), 1 system (context), then U1,A1,U2,A2,U3
	assert len(messages) == 1 + 1 + 2 * 2 + 1
	assert messages[-1].content == "U3"


def test_safe_invoke_llm_handles_failure(monkeypatch):
	app = import_app()

	class DummyLLM:
		def invoke(self, _):
			raise RuntimeError("boom")

	# Force build_llm to return a failing LLM
	monkeypatch.setattr(app, "build_llm", lambda: DummyLLM())
	ok, text = app.safe_invoke_llm([], "unit-test")
	assert ok is False
	assert "error" in text.lower()


