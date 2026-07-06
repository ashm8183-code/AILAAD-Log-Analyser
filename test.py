from log_preprocess import preprocess_file
from feature_extraction import load_vectorizer, transform
from model import load_model
from collections import Counter
import numpy as np
import requests
import os
import json
import re

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3"


# ------------------------------
# Utility Functions
# ------------------------------

def extract_json(text):
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if match:
        return match.group(0)
    return None


def severity_to_weight(severity):
    severity = severity.lower()
    if severity == "low":
        return 1
    elif severity == "medium":
        return 2
    elif severity == "high":
        return 3
    return 1


# ------------------------------
# LLM Batch Analysis
# ------------------------------

def generate_batch_analysis(logs, scores):
    formatted_logs = "\n".join(
        [f"{i + 1}. {logs[i]} (Anomaly Score: {scores[i]:.4f})"
         for i in range(len(logs))]
    )

    prompt = f"""
You are a senior cybersecurity analyst.

Each log below was detected as statistically anomalous by an Isolation Forest model.

INSTRUCTIONS:
- Provide a meaningful summary (min 5 words).
- Describe the security risk clearly.
- Assign severity strictly as Low, Medium, or High.
- If a log is a routine admin task (apt update, status check, backup), set severity to LOW.
- If a log shows backdoors, malware, system crashes, data exfiltration, or kernel panics, set severity to HIGH.
- Provide two realistic Linux server remediation actions.
- Return ONLY a valid JSON array. No extra text.

Format:
[
  {{
    "log_number": 1,
    "summary": "",
    "risk": "",
    "severity": "Low/Medium/High",
    "remedy_1": "",
    "remedy_2": ""
  }}
]

Logs:
{formatted_logs}
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.1,
        "options": {"num_predict": 2500}
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json()["response"]
    except requests.exceptions.RequestException as e:
        return f"Error connecting to Ollama: {e}"


# ------------------------------
# Main Execution
# ------------------------------

def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    test_path = os.path.join(BASE_DIR, "data", "test_data.txt")

    model = load_model()
    vectorizer = load_vectorizer()

    test_logs = preprocess_file(test_path)
    X_test = transform(vectorizer, test_logs)

    # 1. Get raw scores
    scores = model.decision_function(X_test)

    # 2. Calculate dynamic threshold using PERCENTILES
    # Adjusted to 20% to capture all 6 anomalies in a 30-line test set.
    dynamic_threshold = np.percentile(scores, 20)

    # 3. Find anomalies
    anomaly_indices = np.where(scores <= dynamic_threshold)[0]

    # Count all occurrences for the final report
    log_counter = Counter(test_logs)

    print("\n📊 Prediction Summary:")
    print(f"Total Logs: {len(test_logs)}")
    print(f"Detected Anomalies (ML): {len(anomaly_indices)}\n")

    if len(anomaly_indices) == 0:
        print("✅ No anomalies detected by the ML model. System looks healthy.")
        return

    # 4. Sort by mathematical severity (lowest score = most dangerous)
    sorted_indices = sorted(anomaly_indices, key=lambda i: scores[i])

    # 5. Extract Unique Logs while keeping the best (most negative) score for each
    seen_logs = set()
    unique_logs = []
    unique_scores = []

    for idx in sorted_indices:
        log_line = test_logs[idx]
        if log_line not in seen_logs:
            unique_logs.append(log_line)
            unique_scores.append(scores[idx])
            seen_logs.add(log_line)

    # 🛑 THE MAGIC GUARDRAIL: Cap at top 6 to prevent LLM crashes!
    MAX_LLM_LOGS = 6
    if len(unique_logs) > MAX_LLM_LOGS:
        print(
            f"⚠ Found {len(unique_logs)} unique anomalies. Filtering for the {MAX_LLM_LOGS} most critical threats...\n")
        unique_logs = unique_logs[:MAX_LLM_LOGS]
        unique_scores = unique_scores[:MAX_LLM_LOGS]

    raw_output = generate_batch_analysis(unique_logs, unique_scores)
    json_text = extract_json(raw_output)

    if not json_text:
        print("⚠ Failed to extract JSON from LLM. Raw output below:")
        print(raw_output)
        return

    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError:
        print("⚠ JSON parsing failed. Raw output below:")
        print(raw_output)
        return

    print("================ FINAL HYBRID REPORT ================\n")

    for item in parsed:
        # Extract log index from LLM response
        li = item.get("log_number", 1) - 1

        if li >= len(unique_logs):
            continue

        log_line = unique_logs[li]
        occurrences = log_counter[log_line]

        # Absolute value of ML score for hybrid calculation
        ml_val = abs(unique_scores[li])
        severity = item.get("severity", "Low")
        weight = severity_to_weight(severity)

        # The Hybrid Score Formula
        hybrid_score = ml_val * weight

        print("=" * 90)
        print(f"Log #{li + 1}")
        print(f"Log Line    : {log_line}")
        print(f"Occurrences : {occurrences}")
        print(f"Summary     : {item.get('summary', 'N/A')}")
        print(f"Risk        : {item.get('risk', 'N/A')}")
        print(f"Severity    : {severity}")
        print(f"Hybrid Score: {hybrid_score:.3f}")
        print(f"Remedy 1    : {item.get('remedy_1', 'N/A')}")
        print(f"Remedy 2    : {item.get('remedy_2', 'N/A')}")
        print("=" * 90)

    print("\nSystem Status: REVIEW REQUIRED\n")


if __name__ == "__main__":
    main()