"""
Main entry point for the LLM4BC Orchestrator-Subagent system

Usage:
    python main.py --query "Your natural language query here"

Example:
    python main.py --query "Get the top 10 transactions from epoch 280 and calculate their average value"
"""
import os
import argparse
from dotenv import load_dotenv
from agents.orchestrator import OrchestratorAgent


def main():
    """Main function to run the orchestrator system"""
    # Load environment variables
    load_dotenv()

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="LLM4BC Orchestrator-Subagent System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --query "Return the top 10 transactions with their inputs and outputs"
  python main.py --query "Calculate the Gini index of stakes in epoch 280 and visualize it"
  python main.py --query "Get all pools in epoch 280, calculate median rewards, and create a scatter plot"
        """
    )

    parser.add_argument(
        "--query",
        "-q",
        type=str,
        required=True,
        help="Natural language query to process"
    )

    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="gpt-4o",
        help="OpenAI model to use (default: gpt-4o)"
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed execution logs"
    )

    args = parser.parse_args()

    # Get database connection string from environment
    db_connection_string = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://map_llm_junyong_zixian:kaj2#snr928jseh34@172.23.50.234:5432/cexplorer"
    )

    # Verify OpenAI API key
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        print("ERROR: OPENAI_API_KEY not found in environment variables")
        print("Please set it in your .env file or export it as an environment variable")
        return 1

    print("="*60)
    print("LLM4BC Orchestrator-Subagent System")
    print("="*60)
    print(f"Query: {args.query}")
    print(f"Model: {args.model}")
    print("="*60)
    print()

    try:
        # Initialize orchestrator
        orchestrator = OrchestratorAgent(
            db_connection_string=db_connection_string,
            model=args.model
        )

        # Run the query
        print("Starting workflow execution...\n")
        final_state = orchestrator.run(args.query)

        # Print results
        if args.verbose:
            print("\n" + "="*60)
            print("DETAILED EXECUTION LOG")
            print("="*60)
            for msg in final_state.get("messages", []):
                print(f"\n{msg.__class__.__name__}: {msg.content[:500]}")
                if len(msg.content) > 500:
                    print("... (truncated)")

        # Print final summary (last message is the summary)
        messages = final_state.get("messages", [])
        if messages:
            final_message = messages[-1]
            print("\n" + final_message.content)

        # Return success if SQL agent succeeded at minimum
        if final_state.get("sql_success"):
            print("\n✓ Workflow completed successfully!")
            return 0
        else:
            print("\n✗ Workflow failed")
            return 1

    except KeyboardInterrupt:
        print("\n\nWorkflow interrupted by user")
        return 130

    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
