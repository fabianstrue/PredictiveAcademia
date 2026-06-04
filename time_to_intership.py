from datetime import datetime
import re
import numpy as np


def parse_date(date_str):
    date_str = date_str.replace('ss', '').replace('ws', '')

    date_match = re.search(r'\d{4}-\d{2}-\d{2}', date_str)
    if date_match:
        return datetime.strptime(date_match.group(), "%Y-%m-%d").date()

    if len(date_str) == 8:
        return datetime.strptime(date_str, "%Y%m%d").date()

    raise ValueError(f"Unable to parse date from: {date_str}")


def calc_semester_durations(file_path):
    with file_path.open('r') as file:
        text_data = file.readlines()

    durations = []

    for line in text_data:
        if "Enrolled" in line and "Praxis" in line:
            enroll_str, praxis_str = line.split(',')
            enroll_date = parse_date(enroll_str.split(":")[1].strip())
            praxis_date_str = praxis_str.split(":")[1].strip()

            if "ws" in praxis_date_str:
                praxis_date_str = praxis_date_str[:-2] + "1001"  # October 1st
            elif "ss" in praxis_date_str:
                praxis_date_str = praxis_date_str[:-2] + "0401"  # April 1st

            praxis_date = parse_date(praxis_date_str)

            duration = (praxis_date - enroll_date).days
            durations.append(duration)

    semester_durations = [value / 182.5 for value in durations]
    return semester_durations


def calc_inter_stat_values(file_path):
    semester_durations = calc_semester_durations(file_path)
    average_duration = np.mean(semester_durations)
    std_duration = np.std(semester_durations)

    return average_duration, std_duration


# file_path = Path(r'D:\Users\Fabian\Documents\#FH\Bachelorarbeit\praxis_semester.txt')
