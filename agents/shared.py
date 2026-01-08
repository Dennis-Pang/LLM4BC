"""
Shared utilities and state definitions for the agent system
"""
import os
from typing import Annotated, List, Dict, Any, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, BaseMessage


class AgentState(TypedDict):
    """State shared across all agents in the system"""
    messages: Annotated[List[AnyMessage], add_messages]
    user_query: str
    case_number: int
    case_dir: str

    # Query decomposition
    sql_task: Optional[str]
    data_processing_task: Optional[str]
    visualization_task: Optional[str]

    # SQL Agent outputs
    sql_success: Optional[bool]
    sql_error: Optional[str]
    query_result_path: Optional[str]
    tables_schema_path: Optional[str]

    # Data Processing Agent outputs
    processing_success: Optional[bool]
    processing_error: Optional[str]
    processed_data_path: Optional[str]

    # Visualization Agent outputs
    visualization_success: Optional[bool]
    visualization_error: Optional[str]
    visualization_path: Optional[str]


class SubAgentResponse(TypedDict):
    """Standard response format for subagents"""
    success: bool
    message: str
    error: Optional[str]
    outputs: Optional[Dict[str, Any]]


def get_case_number(directory: str, prefix: str = "case") -> int:
    """
    Get the current case number by scanning the directory for existing case folders.
    """
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        return 0

    existing_dirs = [
        d for d in os.listdir(directory)
        if os.path.isdir(os.path.join(directory, d))
    ]

    case_numbers = [
        int(d.replace(prefix, ''))
        for d in existing_dirs
        if d.startswith(prefix) and d[len(prefix):].isdigit()
    ]

    return max(case_numbers) if case_numbers else 0


def get_next_case_number(directory: str, prefix: str = "case") -> int:
    """
    Get the next case number.
    """
    current = get_case_number(directory, prefix)
    return current + 1


def create_case_directory(results_dir: str) -> tuple[int, str]:
    """
    Create a new case directory and return the case number and path.
    """
    case_number = get_next_case_number(results_dir)
    case_dir = os.path.join(results_dir, f"case{case_number}")
    os.makedirs(case_dir, exist_ok=True)
    return case_number, case_dir


def get_project_root() -> str:
    """Get the project root directory"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_results_dir() -> str:
    """Get the results directory path"""
    return os.path.join(get_project_root(), 'results')
