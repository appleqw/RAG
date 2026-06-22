import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

QUESTION_FILE = ROOT / "data" / "qasper_lightrag" / "questions" / "qasper_questions.jsonl"
ANSWER_FILE = ROOT / "outputs" / "answers" / "qasper_hybrid.jsonl"


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def main():
    print("=" * 80)
    print("Check QASPER questions")
    print("=" * 80)

    questions = load_jsonl(QUESTION_FILE)
    print(f"question samples: {len(questions)}")

    num_gold_answer_empty = sum(1 for x in questions if not x.get("gold_answers"))
    num_gold_evidence_empty = sum(1 for x in questions if not x.get("gold_evidence"))
    num_yes_no = sum(1 for x in questions if x.get("is_yes_no"))
    num_unanswerable = sum(1 for x in questions if x.get("is_unanswerable"))

    print(f"gold_answers empty : {num_gold_answer_empty}/{len(questions)}")
    print(f"gold_evidence empty: {num_gold_evidence_empty}/{len(questions)}")
    print(f"yes/no questions   : {num_yes_no}")
    print(f"unanswerable       : {num_unanswerable}")

    print("\nFirst question example:")
    print(json.dumps(questions[0], ensure_ascii=False, indent=2)[:3000])

    print("\n" + "=" * 80)
    print("Check generated answers")
    print("=" * 80)

    if not ANSWER_FILE.exists():
        print(f"Answer file not found: {ANSWER_FILE}")
        return

    answers = load_jsonl(ANSWER_FILE)
    print(f"answer samples: {len(answers)}")

    num_pred_empty = sum(1 for x in answers if not x.get("prediction"))
    num_context_empty = sum(1 for x in answers if not x.get("retrieved_context"))
    num_retrieved_evidence_empty = sum(1 for x in answers if not x.get("retrieved_evidence"))

    print(f"prediction empty        : {num_pred_empty}/{len(answers)}")
    print(f"retrieved_context empty : {num_context_empty}/{len(answers)}")
    print(f"retrieved_evidence empty: {num_retrieved_evidence_empty}/{len(answers)}")

    print("\nFirst answer example:")
    first = answers[0]
    debug_item = {
        "id": first.get("id"),
        "question": first.get("question"),
        "gold_answers": first.get("gold_answers"),
        "gold_evidence": first.get("gold_evidence"),
        "prediction": first.get("prediction"),
        "retrieved_evidence_count": len(first.get("retrieved_evidence", [])),
        "retrieved_evidence_first": first.get("retrieved_evidence", [])[:2],
        "error": first.get("error"),
    }
    print(json.dumps(debug_item, ensure_ascii=False, indent=2)[:5000])


if __name__ == "__main__":
    main()