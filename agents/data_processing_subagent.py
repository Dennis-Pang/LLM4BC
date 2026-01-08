"""
Data Processing Subagent
Handles data transformation with think tool for requirement analysis
"""
import os
from typing import Literal
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
import pandas as pd

from .shared import AgentState
from .tools import (
    read_csv_schema,
    save_file_to_filesystem,
    execute_bash_command,
    think_and_analyze,
)


class DataProcessingSubAgent:
    """Data Processing Subagent for data transformation"""

    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the data processing subagent workflow graph"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("read_data_schema", self._read_data_schema_node)
        workflow.add_node("analyze_requirements", self._analyze_requirements_node)
        workflow.add_node("generate_processing_script", self._generate_script_node)
        workflow.add_node("execute_processing", self._execute_processing_node)

        # Define edges
        workflow.add_edge(START, "read_data_schema")
        workflow.add_edge("read_data_schema", "analyze_requirements")
        workflow.add_conditional_edges(
            "analyze_requirements",
            self._route_after_analysis,
            {
                "generate": "generate_processing_script",
                "skip": END
            }
        )
        workflow.add_edge("generate_processing_script", "execute_processing")
        workflow.add_conditional_edges(
            "execute_processing",
            self._route_after_execution,
            {
                "success": END,
                "retry": "generate_processing_script",
                "fail": END
            }
        )

        return workflow.compile()

    def _read_data_schema_node(self, state: AgentState) -> AgentState:
        """Read the schema of data from SQL agent"""
        query_result_path = state.get("query_result_path", "")

        if not query_result_path or not os.path.exists(query_result_path):
            messages = state.get("messages", [])
            messages.append(AIMessage(content="ERROR: Query result file not found"))
            return {
                **state,
                "messages": messages,
                "processing_success": False,
                "processing_error": "Query result file not found"
            }

        # Read CSV schema
        schema_info = read_csv_schema.invoke({"csv_path": query_result_path})

        # Also read table schemas if available
        tables_schema_path = state.get("tables_schema_path", "")
        table_schemas = ""
        if tables_schema_path and os.path.exists(tables_schema_path):
            with open(tables_schema_path, 'r') as f:
                table_schemas = f.read()

        messages = state.get("messages", [])
        messages.append(AIMessage(content=f"Data schema read: {schema_info['shape']} rows/cols"))

        return {
            **state,
            "messages": messages,
            "data_schema": schema_info,
            "table_schemas": table_schemas
        }

    def _analyze_requirements_node(self, state: AgentState) -> AgentState:
        """Use think tool to analyze if processing requirements are clear"""
        data_processing_task = state.get("data_processing_task", "")

        if not data_processing_task or data_processing_task.strip().lower() in ["none", "no processing needed", ""]:
            messages = state.get("messages", [])
            messages.append(AIMessage(content="No data processing required - skipping"))
            return {
                **state,
                "messages": messages,
                "processing_needed": False,
                "processing_success": True
            }

        # Get context
        data_schema = state.get("data_schema", {})
        context = f"""
Data Schema:
- Shape: {data_schema.get('shape', 'unknown')}
- Columns: {', '.join(data_schema.get('columns', []))}
- Data Types: {data_schema.get('dtypes', {})}
- Null Counts: {data_schema.get('null_counts', {})}
- Sample Data: {data_schema.get('sample', [])}

Table Schemas from SQL:
{state.get('table_schemas', 'Not available')}
"""

        # Use think tool
        think_prompt = think_and_analyze.invoke({
            "task_description": data_processing_task,
            "context": context
        })

        # Analyze with LLM
        analysis_prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a data processing expert. Analyze the task requirements carefully.

Check for:
1. Ambiguities or unclear specifications
2. Missing parameters (e.g., how to handle missing values, outliers)
3. Logical errors or contradictions
4. Data availability and format compatibility

Respond in JSON format:
{{
    "clear": true/false,
    "issues": ["list of issues if any"],
    "recommendations": ["suggestions to clarify"],
    "assumptions": ["assumptions that need to be made"],
    "can_proceed": true/false
}}"""),
            HumanMessage(content=f"{think_prompt}")
        ])

        response = self.llm.invoke(analysis_prompt.format_messages())

        messages = state.get("messages", [])
        messages.append(response)

        # Parse response
        import json
        try:
            analysis = json.loads(response.content)
            can_proceed = analysis.get("can_proceed", False)

            if not can_proceed:
                return {
                    **state,
                    "messages": messages,
                    "processing_success": False,
                    "processing_error": f"Requirements unclear: {', '.join(analysis.get('issues', []))}",
                    "processing_needed": False
                }

            return {
                **state,
                "messages": messages,
                "processing_analysis": analysis,
                "processing_needed": True
            }
        except:
            # If parsing fails, assume we can proceed
            return {
                **state,
                "messages": messages,
                "processing_needed": True
            }

    def _generate_script_node(self, state: AgentState) -> AgentState:
        """Generate Python script for data processing"""
        data_processing_task = state.get("data_processing_task", "")
        data_schema = state.get("data_schema", {})
        analysis = state.get("processing_analysis", {})

        query_result_path = state.get("query_result_path", "")
        case_dir = state.get("case_dir", "")

        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a Python data processing expert. Generate a complete, executable Python script.

Requirements:
1. Read data from the query_result.csv file
2. Perform the requested data processing operations
3. Save the processed data to 'processed_data.csv' in the same directory
4. Handle missing values appropriately
5. Include error handling
6. Use pandas for data manipulation

The script must be complete and executable standalone.
Return ONLY the Python code, no explanations."""),
            HumanMessage(content=f"""Task: {data_processing_task}

Input file: {query_result_path}
Output file: {os.path.join(case_dir, 'processed_data.csv')}

Data Schema:
- Columns: {', '.join(data_schema.get('columns', []))}
- Types: {data_schema.get('dtypes', {})}

Analysis insights:
{analysis}

Generate the Python script:""")
        ])

        response = self.llm.invoke(prompt.format_messages())
        script_content = response.content.strip()

        # Clean up code (remove markdown blocks)
        if script_content.startswith("```"):
            lines = script_content.split("\n")
            script_content = "\n".join(lines[1:-1]) if len(lines) > 2 else script_content
            # Remove python language specifier
            if script_content.startswith("python"):
                script_content = "\n".join(script_content.split("\n")[1:])

        # Save script
        script_path = os.path.join(case_dir, "processing_script.py")
        save_file_to_filesystem.invoke({
            "content": script_content,
            "filename": "processing_script.py",
            "case_dir": case_dir
        })

        messages = state.get("messages", [])
        messages.append(AIMessage(content=f"Generated processing script at {script_path}"))

        return {
            **state,
            "messages": messages,
            "processing_script_path": script_path,
            "processing_script": script_content
        }

    def _execute_processing_node(self, state: AgentState) -> AgentState:
        """Execute the processing script using bash tool"""
        script_path = state.get("processing_script_path", "")
        case_dir = state.get("case_dir", "")

        if not script_path or not os.path.exists(script_path):
            messages = state.get("messages", [])
            messages.append(AIMessage(content="ERROR: Processing script not found"))
            return {
                **state,
                "messages": messages,
                "processing_success": False,
                "processing_error": "Script file not found"
            }

        # Execute using bash tool
        result = execute_bash_command.invoke({
            "command": f"python {script_path}",
            "working_dir": case_dir
        })

        messages = state.get("messages", [])

        if result["success"]:
            # Check if output file was created
            processed_data_path = os.path.join(case_dir, "processed_data.csv")

            if os.path.exists(processed_data_path):
                messages.append(AIMessage(content=f"Processing successful. Data saved to {processed_data_path}"))
                return {
                    **state,
                    "messages": messages,
                    "processing_success": True,
                    "processed_data_path": processed_data_path,
                    "processing_retry_count": 0
                }
            else:
                messages.append(AIMessage(content=f"Script ran but output file not created. Stdout: {result['stdout']}"))
                return {
                    **state,
                    "messages": messages,
                    "processing_success": False,
                    "processing_error": "Output file not created"
                }
        else:
            error_msg = f"Script execution failed: {result['stderr']}"
            messages.append(AIMessage(content=error_msg))

            retry_count = state.get("processing_retry_count", 0)

            return {
                **state,
                "messages": messages,
                "processing_success": False,
                "processing_error": error_msg,
                "processing_retry_count": retry_count + 1
            }

    def _route_after_analysis(self, state: AgentState) -> Literal["generate", "skip"]:
        """Route after requirement analysis"""
        if state.get("processing_needed") is False:
            return "skip"
        return "generate"

    def _route_after_execution(self, state: AgentState) -> Literal["success", "retry", "fail"]:
        """Route after script execution"""
        if state.get("processing_success"):
            return "success"

        retry_count = state.get("processing_retry_count", 0)
        if retry_count >= 2:
            return "fail"

        return "retry"

    def run(self, state: AgentState) -> AgentState:
        """Run the data processing subagent"""
        result = self.graph.invoke(state)
        return result
