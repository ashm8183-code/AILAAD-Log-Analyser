import re

def clean_log_line(line: str) -> str:
    """
    Cleans a single log line by removing timestamps,
    IP addresses, numbers, and extra spaces.
    """

    # Remove timestamps (common syslog format)
    line = re.sub(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b.*?\d{2}:\d{2}:\d{2}', '', line)

    # Remove IP addresses
    line = re.sub(r'\b\d{1,3}(?:\.\d{1,3}){3}\b', 'IP', line)

    # Remove numbers
    line = re.sub(r'\b\d+\b', '', line)

    # Remove special characters except words
    line = re.sub(r'[^\w\s]', ' ', line)

    # Lowercase
    line = line.lower()

    # Remove extra spaces
    line = re.sub(r'\s+', ' ', line).strip()

    return line


def preprocess_file(file_path: str):
    """
    Reads log file and returns cleaned log list.
    """
    cleaned_logs = []

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line:
                cleaned_line = clean_log_line(line)
                cleaned_logs.append(cleaned_line)

    return cleaned_logs