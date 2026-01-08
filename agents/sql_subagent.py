"""
SQL Subagent
Handles data retrieval with metadata reading and safety checks
"""
import os
import csv
from typing import Literal, Dict, Any
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
import pandas as pd
from sqlalchemy import create_engine

from .shared import AgentState, SubAgentResponse
from .tools import (
    read_table_metadata_list,
    read_table_schemas,
    check_sql_safety,
    save_file_to_filesystem,
)


class SQLSubAgent:
    """SQL Subagent for data retrieval with safety checks"""

    def __init__(self, db_connection_string: str, model: str = "gpt-4o"):
        self.db_connection_string = db_connection_string
        self.model = model
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the SQL subagent workflow graph"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("read_metadata", self._read_metadata_node)
        workflow.add_node("check_feasibility", self._check_feasibility_node)
        workflow.add_node("read_schemas", self._read_schemas_node)
        workflow.add_node("generate_sql", self._generate_sql_node)
        workflow.add_node("safety_check_soft", self._safety_check_soft_node)
        workflow.add_node("safety_check_hard", self._safety_check_hard_node)
        workflow.add_node("execute_sql", self._execute_sql_node)

        # Define edges
        workflow.add_edge(START, "read_metadata")
        workflow.add_edge("read_metadata", "check_feasibility")
        workflow.add_conditional_edges(
            "check_feasibility",
            self._route_after_feasibility,
            {
                "read_schemas": "read_schemas",
                "end": END
            }
        )
        workflow.add_edge("read_schemas", "generate_sql")
        workflow.add_edge("generate_sql", "safety_check_soft")
        workflow.add_edge("safety_check_soft", "safety_check_hard")
        workflow.add_conditional_edges(
            "safety_check_hard",
            self._route_after_safety_check,
            {
                "execute": "execute_sql",
                "regenerate": "generate_sql",
                "fail": END
            }
        )
        workflow.add_edge("execute_sql", END)

        return workflow.compile()

    def _read_metadata_node(self, state: AgentState) -> AgentState:
        """Read table metadata list"""
        metadata = read_table_metadata_list.invoke({})

        # Save metadata to case directory
        save_file_to_filesystem.invoke({
            "content": metadata,
            "filename": "table_metadata.txt",
            "case_dir": state["case_dir"]
        })

        messages = state.get("messages", [])
        messages.append(
            AIMessage(content=f"Read table metadata:\n{metadata[:500]}...")
        )

        return {**state, "messages": messages}

    def _check_feasibility_node(self, state: AgentState) -> AgentState:
        """Check if the SQL task is feasible with available tables"""
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a database expert. Given a user's SQL task and available table metadata,
determine if the task is feasible.

If feasible, identify which tables are needed and return them as a JSON list.
If not feasible, explain why and suggest alternatives.

Table metadata format:
table_name
Description of the table

Your response should be in this format:
{{
    "feasible": true/false,
    "reason": "explanation",
    "tables_needed": ["table1", "table2", ...]
}}"""),
            HumanMessage(content=f"SQL Task: {state['sql_task']}\n\nAvailable tables:\n{read_table_metadata_list.invoke({})}")
        ])

        response = self.llm.invoke(prompt.format_messages())

        messages = state.get("messages", [])
        messages.append(response)

        # Parse response (simplified - in production, use structured output)
        content = response.content
        if '"feasible": true' in content.lower() or '"feasible":true' in content.lower():
            # Extract tables (simplified parsing)
            import json
            try:
                data = json.loads(content)
                tables_needed = data.get("tables_needed", [])
                return {**state, "messages": messages, "tables_needed": tables_needed}
            except:
                # Fallback: extract from text
                return {**state, "messages": messages, "tables_needed": []}
        else:
            return {
                **state,
                "messages": messages,
                "sql_success": False,
                "sql_error": "Task not feasible with available data"
            }

    def _read_schemas_node(self, state: AgentState) -> AgentState:
        """Read detailed schemas for needed tables"""
        tables_needed = state.get("tables_needed", [])

        if not tables_needed:
            messages = state.get("messages", [])
            messages.append(AIMessage(content="No tables needed - skipping schema read"))
            return {**state, "messages": messages}

        schemas = read_table_schemas.invoke({"table_names": tables_needed})

        # Save schemas to case directory
        schema_path = os.path.join(state["case_dir"], "tables_schema.txt")
        save_file_to_filesystem.invoke({
            "content": schemas,
            "filename": "tables_schema.txt",
            "case_dir": state["case_dir"]
        })

        messages = state.get("messages", [])
        messages.append(AIMessage(content=f"Read schemas for tables: {', '.join(tables_needed)}"))

        return {
            **state,
            "messages": messages,
            "tables_schema_path": schema_path
        }

    def _generate_sql_node(self, state: AgentState) -> AgentState:
        """Generate SQL query based on task and schemas"""
        # Read schemas from file
        schema_path = state.get("tables_schema_path", "")
        schemas = ""
        if schema_path and os.path.exists(schema_path):
            with open(schema_path, 'r') as f:
                schemas = f.read()

        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a SQL expert. Generate a syntactically correct and optimized PostgreSQL query.

Guidelines:
- Only query relevant columns, not all columns
- Use indexed columns in WHERE and ORDER BY clauses when possible
- Use UNION ALL instead of UNION when duplicates are acceptable
- Use LIMIT for large result sets
- Never use DML statements (INSERT, UPDATE, DELETE, DROP, etc.)
- Return ONLY the SQL query, nothing else"""),
            HumanMessage(content=f"Task: {state['sql_task']}\n\nTable Schemas:\n{schemas}\n\nGenerate the SQL query:")
        ])

        response = self.llm.invoke(prompt.format_messages())
        sql_query = response.content.strip()

        # Clean up SQL (remove markdown code blocks if present)
        if sql_query.startswith("```"):
            lines = sql_query.split("\n")
            sql_query = "\n".join(lines[1:-1]) if len(lines) > 2 else sql_query

        messages = state.get("messages", [])
        messages.append(AIMessage(content=f"Generated SQL:\n{sql_query}"))

        return {**state, "messages": messages, "generated_sql": sql_query}

    def _safety_check_soft_node(self, state: AgentState) -> AgentState:
        """Soft safety check using LLM to review SQL"""
        sql_query = state.get("generated_sql", "")

        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""You are a SQL security expert. Review this SQL query for:
- Syntax errors
- Security issues
- Data type mismatches
- Incorrect joins
- Missing predicates

If you find issues, rewrite the query correctly. If the query is safe and correct, respond with "APPROVED".
Otherwise, respond with the corrected query."""),
            HumanMessage(content=f"SQL Query to review:\n{sql_query}")
        ])

        response = self.llm.invoke(prompt.format_messages())
        review_result = response.content.strip()

        messages = state.get("messages", [])
        messages.append(AIMessage(content=f"Soft safety check: {review_result[:200]}..."))

        # If LLM suggested corrections, update the SQL
        if "APPROVED" not in review_result.upper():
            # Extract corrected SQL
            corrected_sql = review_result
            if corrected_sql.startswith("```"):
                lines = corrected_sql.split("\n")
                corrected_sql = "\n".join(lines[1:-1]) if len(lines) > 2 else corrected_sql

            return {**state, "messages": messages, "generated_sql": corrected_sql}

        return {**state, "messages": messages}

    def _safety_check_hard_node(self, state: AgentState) -> AgentState:
        """Hard-coded safety check for dangerous SQL operations"""
        sql_query = state.get("generated_sql", "")

        safety_result = check_sql_safety.invoke({"sql_query": sql_query})

        messages = state.get("messages", [])

        if not safety_result["safe"]:
            error_msg = f"SAFETY VIOLATION: {', '.join(safety_result['issues'])}"
            messages.append(AIMessage(content=error_msg))
            return {
                **state,
                "messages": messages,
                "sql_success": False,
                "sql_error": error_msg,
                "safety_check_passed": False
            }

        messages.append(AIMessage(content="Hard safety check: PASSED"))
        return {**state, "messages": messages, "safety_check_passed": True}

    def _execute_sql_node(self, state: AgentState) -> AgentState:
        """Execute the SQL query and save results"""
        sql_query = state.get("generated_sql", "")

        try:
            engine = create_engine(self.db_connection_string)

            # Execute query in chunks
            result_path = os.path.join(state["case_dir"], "query_result.csv")
            with open(result_path, 'w', newline='') as csvfile:
                writer = None
                chunksize = 1000

                for chunk in pd.read_sql_query(sql_query, engine, chunksize=chunksize):
                    if writer is None:
                        writer = csv.DictWriter(csvfile, fieldnames=chunk.columns)
                        writer.writeheader()

                    for _, row in chunk.iterrows():
                        writer.writerow(row.to_dict())

            engine.dispose()

            messages = state.get("messages", [])
            messages.append(AIMessage(content=f"SQL executed successfully. Results saved to {result_path}"))

            return {
                **state,
                "messages": messages,
                "sql_success": True,
                "query_result_path": result_path
            }

        except Exception as e:
            messages = state.get("messages", [])
            messages.append(AIMessage(content=f"SQL execution error: {str(e)}"))

            return {
                **state,
                "messages": messages,
                "sql_success": False,
                "sql_error": str(e)
            }

    def _route_after_feasibility(self, state: AgentState) -> Literal["read_schemas", "end"]:
        """Route after feasibility check"""
        if state.get("sql_success") is False:
            return "end"
        return "read_schemas"

    def _route_after_safety_check(self, state: AgentState) -> Literal["execute", "regenerate", "fail"]:
        """Route after safety checks"""
        if state.get("safety_check_passed") is False:
            # Check if we've already tried to regenerate
            regeneration_count = state.get("sql_regeneration_count", 0)
            if regeneration_count >= 2:
                return "fail"
            return "regenerate"
        return "execute"

    def run(self, state: AgentState) -> AgentState:
        """Run the SQL subagent"""
        result = self.graph.invoke(state)
        return result
