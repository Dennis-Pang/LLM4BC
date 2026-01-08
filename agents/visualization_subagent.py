"""
Visualization Subagent
Handles chart/plot generation from processed data
"""
import os
from typing import Literal
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START

from .shared import AgentState
from .tools import (
    read_csv_schema,
    save_file_to_filesystem,
    execute_bash_command,
)


class VisualizationSubAgent:
    """Visualization Subagent for chart generation"""

    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the visualization subagent workflow graph"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("read_processed_data_schema", self._read_data_schema_node)
        workflow.add_node("analyze_visualization_task", self._analyze_task_node)
        workflow.add_node("generate_visualization_script", self._generate_script_node)
        workflow.add_node("execute_visualization", self._execute_visualization_node)

        # Define edges
        workflow.add_edge(START, "read_processed_data_schema")
        workflow.add_edge("read_processed_data_schema", "analyze_visualization_task")
        workflow.add_conditional_edges(
            "analyze_visualization_task",
            self._route_after_analysis,
            {
                "generate": "generate_visualization_script",
                "skip": END
            }
        )
        workflow.add_edge("generate_visualization_script", "execute_visualization")
        workflow.add_conditional_edges(
            "execute_visualization",
            self._route_after_execution,
            {
                "success": END,
                "retry": "generate_visualization_script",
                "fail": END
            }
        )

        return workflow.compile()

    def _read_data_schema_node(self, state: AgentState) -> AgentState:
        """Read the schema of processed data"""
        # Try to read processed data first, fall back to query result
        processed_data_path = state.get("processed_data_path", "")
        query_result_path = state.get("query_result_path", "")

        data_path = processed_data_path if processed_data_path and os.path.exists(processed_data_path) else query_result_path

        if not data_path or not os.path.exists(data_path):
            messages = state.get("messages", [])
            messages.append(AIMessage(content="ERROR: No data file found for visualization"))
            return {
                **state,
                "messages": messages,
                "visualization_success": False,
                "visualization_error": "No data file found"
            }

        # Read CSV schema
        schema_info = read_csv_schema.invoke({"csv_path": data_path})

        messages = state.get("messages", [])
        messages.append(AIMessage(content=f"Visualization data schema: {schema_info['shape']} rows/cols"))

        return {
            **state,
            "messages": messages,
            "visualization_data_path": data_path,
            "visualization_data_schema": schema_info
        }

    def _analyze_task_node(self, state: AgentState) -> AgentState:
        """Analyze the visualization task requirements"""
        visualization_task = state.get("visualization_task", "")

        if not visualization_task or visualization_task.strip().lower() in ["none", "no visualization needed", ""]:
            messages = state.get("messages", [])
            messages.append(AIMessage(content="No visualization required - skipping"))
            return {
                **state,
                "messages": messages,
                "visualization_needed": False,
                "visualization_success": True
            }

        # Analyze the task
        data_schema = state.get("visualization_data_schema", {})

        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a data visualization expert. Analyze the visualization task.

Determine:
1. What type of chart/plot is needed (line, bar, scatter, histogram, etc.)
2. Which columns should be used for x-axis, y-axis, grouping, etc.
3. Any special formatting or styling requirements

Respond in JSON format:
{{
    "chart_type": "type of chart",
    "x_column": "column name",
    "y_column": "column name or list",
    "grouping": "optional grouping column",
    "title": "suggested chart title",
    "special_requirements": ["any special requirements"],
    "can_proceed": true/false,
    "issues": ["any issues"]
}}"""),
            HumanMessage(content=f"""Visualization Task: {visualization_task}

Available Data:
- Columns: {', '.join(data_schema.get('columns', []))}
- Types: {data_schema.get('dtypes', {})}
- Sample: {data_schema.get('sample', [])}

Analyze the task:""")
        ])

        response = self.llm.invoke(prompt.format_messages())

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
                    "visualization_success": False,
                    "visualization_error": f"Cannot create visualization: {', '.join(analysis.get('issues', []))}",
                    "visualization_needed": False
                }

            return {
                **state,
                "messages": messages,
                "visualization_analysis": analysis,
                "visualization_needed": True
            }
        except:
            # If parsing fails, assume we can proceed
            return {
                **state,
                "messages": messages,
                "visualization_needed": True
            }

    def _generate_script_node(self, state: AgentState) -> AgentState:
        """Generate Python script for visualization"""
        visualization_task = state.get("visualization_task", "")
        data_schema = state.get("visualization_data_schema", {})
        analysis = state.get("visualization_analysis", {})
        data_path = state.get("visualization_data_path", "")
        case_dir = state.get("case_dir", "")

        output_path = os.path.join(case_dir, "visualization.png")

        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a Python data visualization expert. Generate a complete, executable Python script.

Requirements:
1. Read data from the provided CSV file
2. Create the requested visualization using matplotlib and/or seaborn
3. Save the plot to the specified output path
4. Use appropriate styling (labels, title, legend, colors)
5. Handle edge cases (missing data, etc.)
6. Close the plot properly to avoid memory issues

The script must be complete and executable standalone.
Return ONLY the Python code, no explanations.

Always include these imports:
```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```"""),
            HumanMessage(content=f"""Task: {visualization_task}

Input file: {data_path}
Output file: {output_path}

Data Schema:
- Columns: {', '.join(data_schema.get('columns', []))}
- Types: {data_schema.get('dtypes', {})}
- Sample: {data_schema.get('sample', [])}

Analysis:
{analysis}

Generate the Python visualization script:""")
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
        script_path = os.path.join(case_dir, "visualization_script.py")
        save_file_to_filesystem.invoke({
            "content": script_content,
            "filename": "visualization_script.py",
            "case_dir": case_dir
        })

        messages = state.get("messages", [])
        messages.append(AIMessage(content=f"Generated visualization script at {script_path}"))

        return {
            **state,
            "messages": messages,
            "visualization_script_path": script_path,
            "visualization_script": script_content,
            "visualization_output_path": output_path
        }

    def _execute_visualization_node(self, state: AgentState) -> AgentState:
        """Execute the visualization script using bash tool"""
        script_path = state.get("visualization_script_path", "")
        output_path = state.get("visualization_output_path", "")
        case_dir = state.get("case_dir", "")

        if not script_path or not os.path.exists(script_path):
            messages = state.get("messages", [])
            messages.append(AIMessage(content="ERROR: Visualization script not found"))
            return {
                **state,
                "messages": messages,
                "visualization_success": False,
                "visualization_error": "Script file not found"
            }

        # Execute using bash tool
        result = execute_bash_command.invoke({
            "command": f"python {script_path}",
            "working_dir": case_dir
        })

        messages = state.get("messages", [])

        if result["success"]:
            # Check if output file was created
            if os.path.exists(output_path):
                messages.append(AIMessage(content=f"Visualization successful. Image saved to {output_path}"))
                return {
                    **state,
                    "messages": messages,
                    "visualization_success": True,
                    "visualization_path": output_path,
                    "visualization_retry_count": 0
                }
            else:
                messages.append(AIMessage(content=f"Script ran but image not created. Stdout: {result['stdout']}"))
                return {
                    **state,
                    "messages": messages,
                    "visualization_success": False,
                    "visualization_error": "Output image not created"
                }
        else:
            error_msg = f"Script execution failed: {result['stderr']}"
            messages.append(AIMessage(content=error_msg))

            retry_count = state.get("visualization_retry_count", 0)

            return {
                **state,
                "messages": messages,
                "visualization_success": False,
                "visualization_error": error_msg,
                "visualization_retry_count": retry_count + 1
            }

    def _route_after_analysis(self, state: AgentState) -> Literal["generate", "skip"]:
        """Route after task analysis"""
        if state.get("visualization_needed") is False:
            return "skip"
        return "generate"

    def _route_after_execution(self, state: AgentState) -> Literal["success", "retry", "fail"]:
        """Route after script execution"""
        if state.get("visualization_success"):
            return "success"

        retry_count = state.get("visualization_retry_count", 0)
        if retry_count >= 2:
            return "fail"

        return "retry"

    def run(self, state: AgentState) -> AgentState:
        """Run the visualization subagent"""
        result = self.graph.invoke(state)
        return result
