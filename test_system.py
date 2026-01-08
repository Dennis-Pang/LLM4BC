"""
Simple test script to verify the refactored system works
"""
import os
os.environ["SKIP_CONFIG_VALIDATION"] = "true"  # Skip validation for testing

from agents.orchestrator import OrchestratorAgent
from agents.shared import get_results_dir


def test_orchestrator_initialization():
    """Test that orchestrator can be initialized"""
    print("Testing Orchestrator initialization...")

    try:
        db_connection = "postgresql+psycopg2://map_llm_junyong_zixian:kaj2#snr928jseh34@172.23.50.234:5432/cexplorer"
        orchestrator = OrchestratorAgent(
            db_connection_string=db_connection,
            model="gpt-4o"
        )
        print("✓ Orchestrator initialized successfully")
        return True
    except Exception as e:
        print(f"✗ Failed to initialize orchestrator: {e}")
        return False


def test_tools():
    """Test that tools can be imported and used"""
    print("\nTesting tools...")

    try:
        from agents.tools import (
            check_sql_safety,
            save_file_to_filesystem,
            read_csv_schema,
        )

        # Test SQL safety check
        result = check_sql_safety.invoke({"sql_query": "SELECT * FROM users"})
        assert result["safe"] == True, "Safe query should pass"

        result = check_sql_safety.invoke({"sql_query": "DROP TABLE users"})
        assert result["safe"] == False, "Dangerous query should fail"

        print("✓ SQL safety check works")

        # Test file operations
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            test_content = "Test content"
            save_result = save_file_to_filesystem.invoke({
                "content": test_content,
                "filename": "test.txt",
                "case_dir": tmpdir
            })
            assert "SUCCESS" in save_result, "File save should succeed"

            print("✓ File operations work")

        return True

    except Exception as e:
        print(f"✗ Tool tests failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_state_management():
    """Test state management functions"""
    print("\nTesting state management...")

    try:
        from agents.shared import create_case_directory, get_next_case_number
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            # Test case number generation
            case_num = get_next_case_number(tmpdir)
            assert case_num == 1, "First case should be 1"

            # Test case directory creation
            case_num, case_dir = create_case_directory(tmpdir)
            assert os.path.exists(case_dir), "Case directory should be created"
            assert case_num == 1, "Case number should be 1"

            # Test next case number
            next_num = get_next_case_number(tmpdir)
            assert next_num == 2, "Next case should be 2"

        print("✓ State management works")
        return True

    except Exception as e:
        print(f"✗ State management tests failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("="*60)
    print("LLM4BC Refactored System - Test Suite")
    print("="*60)

    results = []

    # Run tests
    results.append(("Orchestrator Initialization", test_orchestrator_initialization()))
    results.append(("Tools", test_tools()))
    results.append(("State Management", test_state_management()))

    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")

    print(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        print("\n✓ All tests passed!")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    exit(main())
