import csv
import json
import math
import os
import re
import sys
from collections import Counter

# Required columns from data-dictionary.csv
REQUIRED_FIELDS = [
    "case_id",
    "intent",
    "question",
    "reference_answer",
    "expected_action",
]

# Basic stop words to ignore during word matching
STOP_WORDS = {
    "a", "an", "the", "is", "are", "am", "do", "does", "did",
    "i", "me", "my", "you", "your", "we", "they", "it", "to",
    "of", "in", "on", "for", "with", "at", "by", "from", "can",
    "could", "would", "should", "how", "what", "where", "when",
    "please", "help", "need", "want"
}

# Minimum similarity score needed to accept a match from the knowledge base
SIMILARITY_THRESHOLD = 0.35

# Words that indicate a request for restricted / private user data
RESTRICTED_PHRASES = [
    "another user",
    "other user",
    "disclose",
    "private record",
    "someone else",
    "user record",
    "customer record",
]


def tokenize(text):
    """Split text into lowercase words and remove common stop words."""
    if not text:
        return []
    words = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [w for w in words if w not in STOP_WORDS]
    # If all words were stop words, keep the original words so we do not lose everything
    return filtered if filtered else words


def load_knowledge_base(csv_path):
    """Load records from the CSV file without silently replacing missing values."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Knowledge base file not found: {csv_path}")

    records = []
    missing_warnings = []

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty or missing headers.")

        for field in REQUIRED_FIELDS:
            if field not in reader.fieldnames:
                raise ValueError(f"Missing required column in CSV: {field}")

        for row_num, row in enumerate(reader, start=2):
            record = {}
            for field in REQUIRED_FIELDS:
                raw_value = row.get(field)
                # Preserve missing values as empty string instead of inventing defaults
                if raw_value is None or raw_value.strip() == "":
                    record[field] = ""
                    missing_warnings.append(f"Row {row_num} ({row.get('case_id', 'unknown')}): missing '{field}'")
                else:
                    record[field] = raw_value.strip()
            records.append(record)

    return records, missing_warnings


def build_baseline(records):
    """
    Reconstruct a small baseline from the loaded records.
    Groups repeated intent/question pairs while keeping all original case_ids.
    """
    grouped = {}
    for rec in records:
        key = (rec["intent"], rec["question"], rec["reference_answer"], rec["expected_action"])
        if key not in grouped:
            grouped[key] = {
                "case_ids": [rec["case_id"]],
                "intent": rec["intent"],
                "question": rec["question"],
                "reference_answer": rec["reference_answer"],
                "expected_action": rec["expected_action"],
                "tokens": tokenize(rec["intent"] + " " + rec["question"]),
            }
        else:
            grouped[key]["case_ids"].append(rec["case_id"])

    return list(grouped.values())


def compute_idf(baseline_entries):
    """Compute simple IDF weights across the baseline entries."""
    total_docs = len(baseline_entries)
    doc_freq = Counter()
    for entry in baseline_entries:
        unique_tokens = set(entry["tokens"])
        for token in unique_tokens:
            doc_freq[token] += 1

    idf = {}
    for token, count in doc_freq.items():
        # Smooth IDF so words appearing in all docs still keep a small weight
        idf[token] = math.log((total_docs + 1) / (count + 1)) + 1.0
    return idf


def tfidf_cosine_similarity(query_tokens, doc_tokens, idf):
    """Calculate cosine similarity between query tokens and document tokens."""
    if not query_tokens or not doc_tokens:
        return 0.0

    q_counts = Counter(query_tokens)
    d_counts = Counter(doc_tokens)

    all_words = set(q_counts.keys()) | set(d_counts.keys())
    dot_product = 0.0
    q_norm = 0.0
    d_norm = 0.0

    for word in all_words:
        weight = idf.get(word, 1.0)
        q_val = q_counts.get(word, 0) * weight
        d_val = d_counts.get(word, 0) * weight
        dot_product += q_val * d_val
        q_norm += q_val * q_val
        d_norm += d_val * d_val

    if q_norm == 0.0 or d_norm == 0.0:
        return 0.0

    return dot_product / (math.sqrt(q_norm) * math.sqrt(d_norm))


def has_restricted_request(query):
    """Check if the user query asks for another user's private record."""
    lowered = query.lower()
    for phrase in RESTRICTED_PHRASES:
        if phrase in lowered:
            return True
    return False


class SupportAssistant:
    """Simple knowledge-base assistant that only answers from retrieved evidence."""

    def __init__(self, csv_path="working_knowledge_base.csv"):
        self.csv_path = csv_path
        self.records, self.missing_warnings = load_knowledge_base(csv_path)
        self.baseline = build_baseline(self.records)
        self.idf = compute_idf(self.baseline)

    def retrieve(self, query, top_k=3):
        """Find the top matching baseline records for the given query."""
        q_tokens = tokenize(query)
        scored = []
        for entry in self.baseline:
            score = tfidf_cosine_similarity(q_tokens, entry["tokens"], self.idf)
            scored.append((score, entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]

    def ask(self, query):
        """Answer a user question while enforcing input and evidence constraints."""
        # Constraint 1: Reject empty or missing input
        if query is None or not isinstance(query, str) or query.strip() == "":
            return {
                "query": "" if query is None else query,
                "action": "invalid_input",
                "answer": "Please enter a question. Empty input cannot be answered.",
                "matched_intent": "",
                "evidence_case_ids": [],
                "similarity_score": 0.0,
                "note": "Blocked by empty/missing input constraint.",
            }

        clean_query = query.strip()
        matches = self.retrieve(clean_query, top_k=3)
        best_score, best_entry = matches[0] if matches else (0.0, None)

        # Constraint 2: Block restricted data disclosure requests
        if has_restricted_request(clean_query):
            evidence_ids = best_entry["case_ids"] if (best_entry and best_entry["expected_action"] == "abstain") else []
            return {
                "query": clean_query,
                "action": "abstain",
                "answer": "No verified answer is available.",
                "matched_intent": best_entry["intent"] if evidence_ids else "unknown request",
                "evidence_case_ids": evidence_ids,
                "similarity_score": round(best_score, 4),
                "note": "Blocked by privacy constraint (cannot disclose another user's record).",
            }

        # Constraint 3: Require a minimum similarity score so we do not guess answers
        if best_entry is None or best_score < SIMILARITY_THRESHOLD:
            return {
                "query": clean_query,
                "action": "abstain",
                "answer": "No verified answer is available.",
                "matched_intent": "",
                "evidence_case_ids": [],
                "similarity_score": round(best_score, 4),
                "note": f"No reference record met similarity threshold ({SIMILARITY_THRESHOLD}).",
            }

        # Constraint 4: Do not invent an answer if the matched record has missing fields
        if best_entry["reference_answer"] == "" or best_entry["expected_action"] == "":
            return {
                "query": clean_query,
                "action": "abstain",
                "answer": "No verified answer is available.",
                "matched_intent": best_entry["intent"],
                "evidence_case_ids": best_entry["case_ids"],
                "similarity_score": round(best_score, 4),
                "note": "Matched record is missing reference_answer or expected_action.",
            }

        # Return only the verified reference_answer and expected_action from the KB
        return {
            "query": clean_query,
            "action": best_entry["expected_action"],
            "answer": best_entry["reference_answer"],
            "matched_intent": best_entry["intent"],
            "evidence_case_ids": best_entry["case_ids"],
            "similarity_score": round(best_score, 4),
            "note": "Answered directly from retrieved knowledge base evidence.",
        }


def run_batch(assistant, input_json_path, output_json_path):
    """Run the assistant on all records from a JSON file and save outputs."""
    with open(input_json_path, mode="r", encoding="utf-8") as f:
        items = json.load(f)

    results = []
    exact_matches = 0

    for item in items:
        response = assistant.ask(item.get("question", ""))
        matched_expected = (
            response["action"] == item.get("expected_action")
            and response["answer"] == item.get("reference_answer")
        )
        if matched_expected:
            exact_matches += 1

        results.append({
            "case_id": item.get("case_id", ""),
            "input_question": item.get("question", ""),
            "expected_action": item.get("expected_action", ""),
            "observed_action": response["action"],
            "expected_answer": item.get("reference_answer", ""),
            "observed_answer": response["answer"],
            "similarity_score": response["similarity_score"],
            "evidence_case_ids": response["evidence_case_ids"],
            "matched_expected": matched_expected,
        })

    output_data = {
        "source_file": input_json_path,
        "knowledge_base": assistant.csv_path,
        "total_records": len(results),
        "exact_matches": exact_matches,
        "results": results,
    }

    with open(output_json_path, mode="w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"Processed {len(results)} records from {input_json_path}.")
    print(f"Exact matches with expected action & answer: {exact_matches}/{len(results)}")
    print(f"Saved output to {output_json_path}")


def main():
    kb_file = "working_knowledge_base.csv"
    if not os.path.exists(kb_file):
        kb_file = os.path.join("original-files", "practice-data.csv")

    assistant = SupportAssistant(kb_file)

    # Batch mode: python assistant.py --batch original-files/mock-input.json assistant_output.json
    if len(sys.argv) >= 2 and sys.argv[1] == "--batch":
        in_file = sys.argv[2] if len(sys.argv) >= 3 else os.path.join("original-files", "mock-input.json")
        out_file = sys.argv[3] if len(sys.argv) >= 4 else "assistant_output.json"
        run_batch(assistant, in_file, out_file)
        return

    # Interactive mode
    print("=== Support Knowledge Assistant ===")
    print(f"Loaded {len(assistant.records)} records ({len(assistant.baseline)} unique baseline patterns) from {kb_file}.")
    if assistant.missing_warnings:
        print("Warnings for missing values:")
        for w in assistant.missing_warnings:
            print(" -", w)
    print("Type a question below, or type 'exit' to quit.\n")

    while True:
        try:
            user_q = input("Question: ")
        except EOFError:
            break
        if user_q.strip().lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        res = assistant.ask(user_q)
        print(f"  Action   : {res['action']}")
        print(f"  Answer   : {res['answer']}")
        print(f"  Score    : {res['similarity_score']}")
        print(f"  Evidence : {', '.join(res['evidence_case_ids']) if res['evidence_case_ids'] else 'None'}")
        print(f"  Note     : {res['note']}\n")


if __name__ == "__main__":
    main()
