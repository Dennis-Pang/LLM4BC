"""
Tools for the agent system
Contains: path tool, check tool, think tool, bash tool
"""
import os
import re
import subprocess
from typing import List, Dict, Any
from langchain_core.tools import tool
import pandas as pd


@tool
def read_table_metadata_list() -> str:
    """
    Read the list of all available tables with their descriptions.
    Returns metadata index with table names and descriptions.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    table_index_path = os.path.join(project_root, 'dbschema/table_index.txt')

    try:
        with open(table_index_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return "Error: table_index.txt not found"


@tool
def read_table_schemas(table_names: List[str]) -> str:
    """
    Read detailed schemas for specified tables.
    Args:
        table_names: List of table names to read schemas for
    Returns:
        Combined schema information for all requested tables
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_path = os.path.join(project_root, 'dbschema/cardano_tables/')

    combined_content = ""
    for table_name in table_names:
        file_path = os.path.join(base_path, f"{table_name}.txt")

        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                combined_content += f"\n{'='*60}\n"
                combined_content += f"TABLE: {table_name}\n"
                combined_content += f"{'='*60}\n"
                combined_content += content + "\n"
        else:
            combined_content += f"\nWARNING: Schema file not found for table '{table_name}'\n"

    return combined_content


@tool
def check_sql_safety(sql_query: str) -> Dict[str, Any]:
    """
    Hard-coded safety check for SQL queries.
    Checks for dangerous operations like DELETE, DROP, TRUNCATE, ALTER, etc.

    Args:
        sql_query: The SQL query to check

    Returns:
        Dictionary with 'safe' (bool) and 'issues' (list) keys
    """
    dangerous_keywords = [
        r'\bDROP\b',
        r'\bDELETE\b',
        r'\bTRUNCATE\b',
        r'\bALTER\b',
        r'\bINSERT\b',
        r'\bUPDATE\b',
        r'\bREPLACE\b',
        r'\bCREATE\b',
        r'\bGRANT\b',
        r'\bREVOKE\b',
        r'\bEXEC\b',
        r'\bEXECUTE\b',
    ]

    issues = []
    sql_upper = sql_query.upper()

    for pattern in dangerous_keywords:
        if re.search(pattern, sql_upper, re.IGNORECASE):
            keyword = pattern.replace(r'\b', '').replace('\\', '')
            issues.append(f"Dangerous keyword detected: {keyword}")

    return {
        "safe": len(issues) == 0,
        "issues": issues,
        "query": sql_query
    }


@tool
def save_file_to_filesystem(content: str, filename: str, case_dir: str) -> str:
    """
    Save content to a file in the FileSystem (case directory).

    Args:
        content: Content to save
        filename: Name of the file
        case_dir: Case directory path

    Returns:
        Success message or error
    """
    try:
        os.makedirs(case_dir, exist_ok=True)
        file_path = os.path.join(case_dir, filename)

        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

        return f"SUCCESS: File saved to {file_path}"
    except Exception as e:
        return f"ERROR: Failed to save file - {str(e)}"


@tool
def read_file_from_filesystem(filename: str, case_dir: str) -> str:
    """
    Read a file from the FileSystem (case directory).

    Args:
        filename: Name of the file to read
        case_dir: Case directory path

    Returns:
        File content or error message
    """
    try:
        file_path = os.path.join(case_dir, filename)

        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        return content
    except FileNotFoundError:
        return f"ERROR: File {filename} not found in {case_dir}"
    except Exception as e:
        return f"ERROR: Failed to read file - {str(e)}"


@tool
def read_csv_schema(csv_path: str) -> Dict[str, Any]:
    """
    Read CSV file and return its schema and basic statistics.

    Args:
        csv_path: Path to the CSV file

    Returns:
        Dictionary with schema info, column names, dtypes, shape, etc.
    """
    try:
        df = pd.read_csv(csv_path)

        return {
            "success": True,
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "sample": df.head(3).to_dict('records'),
            "null_counts": df.isnull().sum().to_dict(),
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


@tool
def execute_bash_command(command: str, working_dir: str = None) -> Dict[str, Any]:
    """
    Execute a bash command safely.

    Args:
        command: The bash command to execute
        working_dir: Working directory for the command (optional)

    Returns:
        Dictionary with stdout, stderr, and return code
    """
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            cwd=working_dir,
            timeout=300  # 5 minute timeout
        )

        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "return_code": result.returncode
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": "Command timed out after 300 seconds",
            "return_code": -1
        }
    except Exception as e:
        return {
            "success": False,
            "stdout": "",
            "stderr": str(e),
            "return_code": -1
        }


@tool
def think_and_analyze(task_description: str, context: str) -> str:
    """
    A 'think tool' that helps analyze and clarify task requirements.
    This is a placeholder that formats the thinking process.

    Args:
        task_description: The task to analyze
        context: Additional context (like data schema, previous results, etc.)

    Returns:
        Formatted analysis prompt
    """
    analysis_prompt = f"""
TASK ANALYSIS
=============

Task Description:
{task_description}

Context:
{context}

Analysis Questions:
1. Are there any ambiguities in the task description?
2. Are there any missing parameters or unclear specifications?
3. What assumptions need to be made?
4. What edge cases should be considered?
5. Is the required data available and in the correct format?

Please provide a clear analysis addressing these questions.
"""
    return analysis_prompt


# Export all tools
ALL_TOOLS = [
    read_table_metadata_list,
    read_table_schemas,
    check_sql_safety,
    save_file_to_filesystem,
    read_file_from_filesystem,
    read_csv_schema,
    execute_bash_command,
    think_and_analyze,
]
