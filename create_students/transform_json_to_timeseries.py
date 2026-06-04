import json
import pandas as pd
from pandas import errors
from collections import defaultdict

ID_INTERNSHIP = 999001

class TimeSeriesTransformer:
    def __init__(self, output_json_path):
        self.output_json_path = output_json_path
        self.transformed_data = []

    def save_json(self):
        with open(self.output_json_path, 'w') as json_file:
            json.dump(self.transformed_data, json_file, indent=2)

    def transform_json(self, json_file):
        for index, student_data in json_file.items():
            self.transformed_data.append(self.transform_one(student_data))
        self.save_json()

    def transform_one(self, student_data):
        student_id = student_data['Student']['id']
        enrolled_at = student_data['Student']["enrolledAt"]
        grades = student_data.get('Grades', [])

        semester_info = defaultdict(lambda: {'count': 0, 'average_grade': 0})

        # Count the grades and calculate the average grade for each semester
        for grade in grades:
            semester = grade['semester']
            if grade['grade'] < 5:
                semester_info[semester]['average_grade'] += float(grade['grade'])

    def group_grades_by_semester(self, json_grades):
        grades_by_semester = {}
        for grade in json_grades:
            semester = grade['semester']
            if semester not in grades_by_semester:
                grades_by_semester[semester] = []
            grades_by_semester[semester].append(grade)
        return grades_by_semester

    def calculate_ects(self, json_grades):
        cp = 0
        for grade in json_grades:
            if grade['grade'] < 5:
                cp += grade['creditPoints']
        return cp

    def calculate_average_grade(self, json_grades):
        sum_grade = 0
        nr_grades = 0
        for grade in json_grades:
            if grade['grade'] < 5:
                sum_grade += grade['grade']
                nr_grades += 1
        return sum_grade / nr_grades if nr_grades > 0 else 0

    def check_internship(self, json_grades):
        internship_mod = next(
            (grade for grade in json_grades if grade["moduleNumber"] == ID_INTERNSHIP), None)
        return 'Yes' if internship_mod else 'No'

    def count_fwpm_grades(self, json_grades):
        fwpm_count = sum(1 for grade in json_grades if isinstance(grade, dict) and grade.get('moduleNumber', '').startswith("99999") and grade.get('moduleName', '').lower() == "fwpm")
        return fwpm_count


def main():
    students_json_path = "D:/Users/Fabian/Documents/#FH/Bachelorarbeit/students_json.json"
    time_series_csv_path = "D:/Users/Fabian/Documents/#FH/Bachelorarbeit/student_time_series_data.csv"

    T = TimeSeriesTransformer(time_series_csv_path)

    try:
        students_json = pd.read_json(students_json_path)
    except FileNotFoundError:
        print(f"Error: Students JSON file '{students_json_path}' not found.")
        T.close_csv_file()
        return
    except pd.errors.EmptyDataError:
        print(f"Error: Students JSON file '{students_json_path}' is empty.")
        T.close_csv_file()
        return
    except pd.errors.ParserError:
        print(f"Error: Unable to parse data from students JSON file '{students_json_path}'.")
        T.close_csv_file()
        return

    T.transform_json(students_json)


if __name__ == "__main__":
    main()
