import json
import re
from math_verify import parse, verify


def extract_boxed_answer(text: str) -> str:
    """Extract answer from \\boxed{} command in the text."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = idx
    num_left_braces = 0
    right_brace_idx = None
    while i < len(text):
        if text[i] == "{":
            num_left_braces += 1
        if text[i] == "}":
            num_left_braces -= 1
            if num_left_braces == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return None
    return text[idx + len("\\boxed") + 1 : right_brace_idx]


def extract_answer_line(text: str) -> str:
    """Extract answer from 'Answer: ...' format. Falls back to \\boxed{}."""
    matches = re.findall(r"Answer:\s*(.+)", text)
    if matches:
        answer = matches[-1].strip().rstrip(".")
        return answer
    return extract_boxed_answer(text)


def grade_answer(predicted: str, ground_truth: str) -> bool:
    """Grade predicted answer against ground truth using math_verify."""
    if predicted is None:
        return False
    try:
        if "$" not in predicted:
            predicted = f"${predicted}$"
        if "$" not in ground_truth:
            ground_truth = f"${ground_truth}$"
        pred_parsed = parse(predicted, fallback_mode="no_fallback")
        gt_parsed = parse(ground_truth, fallback_mode="no_fallback")
        return verify(gt_parsed, pred_parsed, timeout_seconds=5)
    except Exception:
        pred_norm = predicted.replace("$", "").replace(" ", "").lower().strip()
        gt_norm = ground_truth.replace("$", "").replace(" ", "").lower().strip()
        return pred_norm == gt_norm


INPUT = "/path/to/your/..."
OUTPUT = "/path/to/your/..."

with open(INPUT) as f:
    data = json.load(f)
print(f"Before: {len(data)}")

bad_reasons = {"error": 0, "null_response": 0, "truncated": 0, "wrong_answer": 0, "no_answer": 0}
clean = []

for i, d in enumerate(data):
    if d.get("error"):
        bad_reasons["error"] += 1
        continue
    resp = d.get("concise_response")
    if resp is None or resp == "":
        bad_reasons["null_response"] += 1
        continue
    if d.get("num_tokens", 0) >= 40000:
        bad_reasons["truncated"] += 1
        continue

    predicted = extract_answer_line(resp)
    ground_truth = d.get("ground_truth", "")
    if predicted is None:
        bad_reasons["no_answer"] += 1
        continue
    if not grade_answer(predicted, str(ground_truth)):
        bad_reasons["wrong_answer"] += 1
        continue

    # Build instruction from question using the same prompt template as evaluate_math.py
    question = d.get("question", "")
    instruction = (
        f"Solve the following math problem step by step. "
        f"The last line of your response should be of the form Answer: $Answer "
        f"(without quotes) where $Answer is the answer to the problem.\n\n"
        f"{question}\n\n"
        f"Remember to put your answer on its own line after \"Answer:\"."
    )

    d["instruction"] = instruction

    clean.append(d)

    if (i + 1) % 2000 == 0:
        print(f"  Processed {i + 1}/{len(data)}...")

print(f"\nAfter: {len(clean)}")
print(f"Removed: {len(data) - len(clean)}")
print(f"  error: {bad_reasons['error']}")
print(f"  null_response: {bad_reasons['null_response']}")
print(f"  truncated: {bad_reasons['truncated']}")
print(f"  no_answer: {bad_reasons['no_answer']}")
print(f"  wrong_answer: {bad_reasons['wrong_answer']}")

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(clean, f, indent=2, ensure_ascii=False)
print(f"Saved to {OUTPUT}")
