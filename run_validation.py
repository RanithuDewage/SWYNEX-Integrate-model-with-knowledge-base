import csv
import json
import os
from datetime import datetime
from assistant import SupportAssistant, run_batch


def run_all_tests():
    assistant = SupportAssistant("working_knowledge_base.csv")

    with open("synthetic_test_cases.json", mode="r", encoding="utf-8") as f:
        test_cases = json.load(f)

    rows = []
    log_lines = []
    log_lines.append("Support Knowledge Assistant - Validation Run Log")
    log_lines.append(f"Run timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_lines.append(f"Knowledge base: {assistant.csv_path} ({len(assistant.records)} records, {len(assistant.baseline)} unique patterns)")
    log_lines.append("-" * 60)

    passed_count = 0

    for tc in test_cases:
        res = assistant.ask(tc["query"])

        expected_text = f"action={tc['expected_action']} | answer={tc['expected_answer']}"
        observed_text = f"action={res['action']} | answer={res['answer']}"

        is_pass = (
            res["action"] == tc["expected_action"]
            and res["answer"] == tc["expected_answer"]
        )
        status = "PASS" if is_pass else "FAIL"
        if is_pass:
            passed_count += 1

        if res["evidence_case_ids"]:
            ev_ids = ", ".join(res["evidence_case_ids"][:3])
            if len(res["evidence_case_ids"]) > 3:
                ev_ids += f" (+{len(res['evidence_case_ids']) - 3} more)"
            evidence_text = f"score={res['similarity_score']}; records=[{ev_ids}]; {res['note']}"
        else:
            evidence_text = f"score={res['similarity_score']}; records=[]; {res['note']}"

        rows.append({
            "test_id": tc["test_id"],
            "test_case": tc["test_case"],
            "expected": expected_text,
            "observed": observed_text,
            "pass_fail": status,
            "evidence": evidence_text,
        })

        log_lines.append(f"[{tc['test_id']}] {tc['test_case']} ({tc['source']})")
        log_lines.append(f"  Input    : {repr(tc['query'])}")
        log_lines.append(f"  Expected : {expected_text}")
        log_lines.append(f"  Observed : {observed_text}")
        log_lines.append(f"  Evidence : {evidence_text}")
        log_lines.append(f"  Result   : {status}")
        log_lines.append("")

    log_lines.append("-" * 60)
    log_lines.append(f"Summary: {passed_count}/{len(test_cases)} validation tests passed.")

    # Save validation-results.csv using the same columns as validation-template.csv
    fieldnames = ["test_id", "test_case", "expected", "observed", "pass_fail", "evidence"]
    with open("validation-results.csv", mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Save readable text log
    with open("validation_log.txt", mode="w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    print("\n".join(log_lines))
    print("\nSaved validation-results.csv and validation_log.txt")

    # Also run batch workflow on original-files/mock-input.json -> assistant_output.json
    mock_input_path = os.path.join("original-files", "mock-input.json")
    print(f"\nRunning batch workflow on {mock_input_path}...")
    run_batch(assistant, mock_input_path, "assistant_output.json")


if __name__ == "__main__":
    run_all_tests()
