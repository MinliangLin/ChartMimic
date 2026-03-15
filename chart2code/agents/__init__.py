from .direct_agent import DirectAgent
from .gpt4evaluation_agent import GPT4EvaluationAgent
from .edit_agent import EditAgent
from common.registry import registry

__all__ = [
    "DirectAgent",
    "GPT4EvaluationAgent",
    "EditAgent",
]


def load_agent(name, config, llm_model):
    agent = registry.get_agent_class(name).from_config(llm_model, config)
    return agent
