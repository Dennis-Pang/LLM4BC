"""
Configuration file for LLM4BC system
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Configuration class for the LLM4BC system"""

    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

    # Database Configuration
    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://map_llm_junyong_zixian:kaj2#snr928jseh34@172.23.50.234:5432/cexplorer"
    )

    # LangChain Configuration
    LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "llm4bc")
    LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")

    # Project Paths
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
    DBSCHEMA_DIR = os.path.join(PROJECT_ROOT, "dbschema")
    TABLE_INDEX_PATH = os.path.join(DBSCHEMA_DIR, "table_index.txt")
    CARDANO_TABLES_DIR = os.path.join(DBSCHEMA_DIR, "cardano_tables")

    # Agent Configuration
    SQL_AGENT_MAX_RETRIES = 2
    PROCESSING_AGENT_MAX_RETRIES = 2
    VISUALIZATION_AGENT_MAX_RETRIES = 2

    # Execution Configuration
    BASH_TIMEOUT = 300  # 5 minutes
    SQL_CHUNK_SIZE = 1000

    @classmethod
    def validate(cls):
        """Validate that required configuration is present"""
        errors = []

        if not cls.OPENAI_API_KEY:
            errors.append("OPENAI_API_KEY is not set")

        if not os.path.exists(cls.DBSCHEMA_DIR):
            errors.append(f"Database schema directory not found: {cls.DBSCHEMA_DIR}")

        if not os.path.exists(cls.TABLE_INDEX_PATH):
            errors.append(f"Table index file not found: {cls.TABLE_INDEX_PATH}")

        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

        return True


# Validate configuration on import (can be disabled for testing)
if os.getenv("SKIP_CONFIG_VALIDATION") != "true":
    try:
        Config.validate()
    except ValueError as e:
        print(f"Warning: {e}")
