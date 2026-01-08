"""
Orchestrator Agent
Main agent that decomposes user queries and coordinates subagents
"""
import os
from typing import Literal
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START

from .shared import AgentState, create_case_directory, get_results_dir
from .sql_subagent import SQLSubAgent
from .data_processing_subagent import DataProcessingSubAgent
from .visualization_subagent import VisualizationSubAgent


class OrchestratorAgent:
    """
    Orchestrator Agent that:
    1. Decomposes user query into: SQL, Data Processing, and Visualization tasks
    2. Calls subagents sequentially
    3. Manages overall workflow
    """

    def __init__(self, db_connection_string: str, model: str = "gpt-4o"):
        self.model = model
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.db_connection_string = db_connection_string

        # Initialize subagents
        self.sql_agent = SQLSubAgent(db_connection_string=db_connection_string, model=model)
        self.data_processing_agent = DataProcessingSubAgent(model=model)
        self.visualization_agent = VisualizationSubAgent(model=model)

        # Build workflow graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the orchestrator workflow graph"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("initialize", self._initialize_node)
        workflow.add_node("decompose_query", self._decompose_query_node)
        workflow.add_node("run_sql_agent", self._run_sql_agent_node)
        workflow.add_node("run_data_processing_agent", self._run_data_processing_agent_node)
        workflow.add_node("run_visualization_agent", self._run_visualization_agent_node)
        workflow.add_node("finalize", self._finalize_node)

        # Define edges
        workflow.add_edge(START, "initialize")
        workflow.add_edge("initialize", "decompose_query")
        workflow.add_edge("decompose_query", "run_sql_agent")
        workflow.add_conditional_edges(
            "run_sql_agent",
            self._route_after_sql,
            {
                "continue": "run_data_processing_agent",
                "fail": "finalize"
            }
        )
        workflow.add_conditional_edges(
            "run_data_processing_agent",
            self._route_after_processing,
            {
                "continue": "run_visualization_agent",
                "fail": "finalize"
            }
        )
        workflow.add_edge("run_visualization_agent", "finalize")
        workflow.add_edge("finalize", END)

        return workflow.compile()

    def _initialize_node(self, state: AgentState) -> AgentState:
        """Initialize the workflow - create case directory"""
        results_dir = get_results_dir()

        # Create new case directory
        case_number, case_dir = create_case_directory(results_dir)

        messages = state.get("messages", [])
        messages.append(AIMessage(content=f"Initialized case {case_number} at {case_dir}"))

        return {
            **state,
            "messages": messages,
            "case_number": case_number,
            "case_dir": case_dir
        }

    def _decompose_query_node(self, state: AgentState) -> AgentState:
        """Decompose user query into SQL, Data Processing, and Visualization tasks"""
        user_query = state.get("user_query", "")

        decomposition_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a task decomposition expert for data analysis workflows.

Given a user query, decompose it into THREE parts:

1. **SQL Task**: What data needs to be retrieved from the database?
   - Describe what tables/columns are needed
   - What filters or conditions should be applied
   - If no data retrieval is needed, say "none"

2. **Data Processing Task**: What transformations/calculations are needed on the data?
   - Statistical calculations (mean, median, aggregations)
   - Filtering or grouping operations
   - Data cleaning or transformations
   - If no processing is needed, say "none"

3. **Visualization Task**: What charts or plots should be created?
   - Type of visualization (line chart, bar chart, scatter plot, etc.)
   - What should be plotted (x-axis, y-axis, groupings)
   - If no visualization is needed, say "none"

Respond in JSON format:
{{
    "sql_task": "description of data retrieval task",
    "data_processing_task": "description of processing task",
    "visualization_task": "description of visualization task",
    "workflow_summary": "brief summary of the complete workflow"
}}

Be specific and clear in each task description."""),
            HumanMessage(content=f"User Query: {user_query}\n\nDecompose this query:")
        ])

        response = self.llm.invoke(decomposition_prompt.format_messages())

        messages = state.get("messages", [])
        messages.append(response)

        # Parse decomposition
        import json
        try:
            decomposition = json.loads(response.content)

            sql_task = decomposition.get("sql_task", "")
            data_processing_task = decomposition.get("data_processing_task", "")
            visualization_task = decomposition.get("visualization_task", "")

            messages.append(AIMessage(content=f"""
Query decomposed:
- SQL: {sql_task[:100]}...
- Processing: {data_processing_task[:100]}...
- Visualization: {visualization_task[:100]}...
"""))

            return {
                **state,
                "messages": messages,
                "sql_task": sql_task,
                "data_processing_task": data_processing_task,
                "visualization_task": visualization_task
            }
        except Exception as e:
            messages.append(AIMessage(content=f"Error parsing decomposition: {str(e)}"))
            # Fallback: use entire query for SQL task
            return {
                **state,
                "messages": messages,
                "sql_task": user_query,
                "data_processing_task": "none",
                "visualization_task": "none"
            }

    def _run_sql_agent_node(self, state: AgentState) -> AgentState:
        """Run the SQL subagent"""
        messages = state.get("messages", [])
        messages.append(AIMessage(content="=== Running SQL Agent ==="))

        try:
            # Run SQL agent
            result_state = self.sql_agent.run(state)

            # Merge state
            merged_state = {**state, **result_state}

            messages = merged_state.get("messages", [])
            if merged_state.get("sql_success"):
                messages.append(AIMessage(content="✓ SQL Agent completed successfully"))
            else:
                messages.append(AIMessage(content=f"✗ SQL Agent failed: {merged_state.get('sql_error', 'Unknown error')}"))

            return {**merged_state, "messages": messages}

        except Exception as e:
            messages.append(AIMessage(content=f"✗ SQL Agent error: {str(e)}"))
            return {
                **state,
                "messages": messages,
                "sql_success": False,
                "sql_error": str(e)
            }

    def _run_data_processing_agent_node(self, state: AgentState) -> AgentState:
        """Run the Data Processing subagent"""
        messages = state.get("messages", [])
        messages.append(AIMessage(content="=== Running Data Processing Agent ==="))

        try:
            # Run data processing agent
            result_state = self.data_processing_agent.run(state)

            # Merge state
            merged_state = {**state, **result_state}

            messages = merged_state.get("messages", [])
            if merged_state.get("processing_success"):
                messages.append(AIMessage(content="✓ Data Processing Agent completed successfully"))
            else:
                error = merged_state.get("processing_error', 'Unknown error')")
                messages.append(AIMessage(content=f"✗ Data Processing Agent failed: {error}"))

            return {**merged_state, "messages": messages}

        except Exception as e:
            messages.append(AIMessage(content=f"✗ Data Processing Agent error: {str(e)}"))
            return {
                **state,
                "messages": messages,
                "processing_success": False,
                "processing_error": str(e)
            }

    def _run_visualization_agent_node(self, state: AgentState) -> AgentState:
        """Run the Visualization subagent"""
        messages = state.get("messages", [])
        messages.append(AIMessage(content="=== Running Visualization Agent ==="))

        try:
            # Run visualization agent
            result_state = self.visualization_agent.run(state)

            # Merge state
            merged_state = {**state, **result_state}

            messages = merged_state.get("messages", [])
            if merged_state.get("visualization_success"):
                messages.append(AIMessage(content="✓ Visualization Agent completed successfully"))
            else:
                error = merged_state.get("visualization_error", "Unknown error")
                messages.append(AIMessage(content=f"✗ Visualization Agent failed: {error}"))

            return {**merged_state, "messages": messages}

        except Exception as e:
            messages.append(AIMessage(content=f"✗ Visualization Agent error: {str(e)}"))
            return {
                **state,
                "messages": messages,
                "visualization_success": False,
                "visualization_error": str(e)
            }

    def _finalize_node(self, state: AgentState) -> AgentState:
        """Finalize the workflow and generate summary"""
        messages = state.get("messages", [])

        # Generate final summary
        summary = f"""
{'='*60}
WORKFLOW COMPLETE
{'='*60}

Case Number: {state.get('case_number', 'N/A')}
Case Directory: {state.get('case_dir', 'N/A')}

Results:
---------
SQL Agent: {'✓ Success' if state.get('sql_success') else '✗ Failed'}
{f"  - Query result: {state.get('query_result_path', 'N/A')}" if state.get('sql_success') else f"  - Error: {state.get('sql_error', 'N/A')}"}

Data Processing: {'✓ Success' if state.get('processing_success') else '✗ Failed' if state.get('processing_success') is False else '⊘ Skipped'}
{f"  - Processed data: {state.get('processed_data_path', 'N/A')}" if state.get('processing_success') else f"  - Error: {state.get('processing_error', 'N/A')}" if state.get('processing_success') is False else ""}

Visualization: {'✓ Success' if state.get('visualization_success') else '✗ Failed' if state.get('visualization_success') is False else '⊘ Skipped'}
{f"  - Image: {state.get('visualization_path', 'N/A')}" if state.get('visualization_success') else f"  - Error: {state.get('visualization_error', 'N/A')}" if state.get('visualization_success') is False else ""}

{'='*60}
"""
        messages.append(AIMessage(content=summary))

        return {**state, "messages": messages}

    def _route_after_sql(self, state: AgentState) -> Literal["continue", "fail"]:
        """Route after SQL agent execution"""
        if state.get("sql_success"):
            return "continue"
        return "fail"

    def _route_after_processing(self, state: AgentState) -> Literal["continue", "fail"]:
        """Route after data processing agent execution"""
        # Continue to visualization even if processing failed (might not need processing)
        return "continue"

    def run(self, user_query: str) -> AgentState:
        """
        Run the orchestrator with a user query

        Args:
            user_query: The user's natural language query

        Returns:
            Final state with all results
        """
        initial_state: AgentState = {
            "messages": [HumanMessage(content=user_query)],
            "user_query": user_query,
            "case_number": 0,
            "case_dir": "",
            "sql_task": None,
            "data_processing_task": None,
            "visualization_task": None,
            "sql_success": None,
            "sql_error": None,
            "query_result_path": None,
            "tables_schema_path": None,
            "processing_success": None,
            "processing_error": None,
            "processed_data_path": None,
            "visualization_success": None,
            "visualization_error": None,
            "visualization_path": None,
        }

        final_state = self.graph.invoke(initial_state)
        return final_state
