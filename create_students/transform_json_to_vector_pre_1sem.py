import csv
import copy
import pandas as pd
from datetime import datetime
from pandas import errors

ID_INTERNSHIP = 999001


class Transformer:
    def __init__(self):
        self.csv_writer = None
        self.csv_file = None

    def close_csv_file(self):
        if not self.csv_file.closed:
            self.csv_file.close()

    def transform_json(self, json_file, output_csv_path):
        with open(output_csv_path, 'w', newline='') as csv_file:
            self.csv_file = open(output_csv_path, "w", newline="")
            self.csv_writer = csv.writer(csv_file)
            self.csv_writer.writerow(['ID', 'Credit Points', 'Enrolled At','Number Of Semesters Enrolled', 'Grade', 'Internship', 'Nr. FWPM', 'Nr. FWPM next Semester'])

            for index, student_data in json_file.items():
                self.csv_writer.writerow(self.transform_one(student_data))
            self.close_csv_file()

    def transform_one(self, student_data):
        latest_semester = self.get_latest_semester_from_student_info(student_data["Grades"])
        # Create a deep copy of student_data
        student_data_minus_1sem = copy.deepcopy(student_data)
        # Now, calculate cutoff_grades before modifying student_data_minus_1sem["Grades"]
        cutoff_grades = [grade for grade in student_data['Grades'] if grade['semester'] == latest_semester]

        # Change student data to remove the latest semester
        credits_to_subtract = sum(grade['creditPoints'] for grade in student_data['Grades'] if grade['semester'] == latest_semester)
        student_data_minus_1sem["Grades"] = [grade for grade in student_data['Grades'] if grade['semester'] != latest_semester]
        student_data_minus_1sem["Student"]["creditPoints"] -= credits_to_subtract
        student_data_minus_1sem["Student"]["semester"] -= 1

        # Create vector with condenced information
        vector = [
            student_data_minus_1sem['Student']["id"],
            self.calculate_ects(student_data_minus_1sem['Grades']),
            datetime.strptime(student_data_minus_1sem['Student']["enrolledAt"], '%Y-%m-%dT%H:%M:%S'),
            student_data_minus_1sem['Student']["semester"],
            self.calculate_grade(student_data_minus_1sem['Grades']),
            self.check_internship(student_data_minus_1sem['Grades']),
            self.count_fwpm(student_data_minus_1sem['Grades']),
            self.count_fwpm(cutoff_grades)
        ]
        return vector

    def get_latest_semester_from_student_info(self, student_grades):
        """
        Extract the latest semester from the student's grades.

        Args:
        student_info (dict): The student information including grades.

        Returns:
        str: The latest semester.
        """
        # Extract semesters from the grades
        semesters = [grade['semester'] for grade in student_grades]

        # Sort the semesters by year and semester_code ('ws' > 'ss'), then return the latest
        latest_semester = sorted(semesters, key=lambda x: self.parse_semester(x), reverse=True)[0]
        return latest_semester

    # Parse semester string into a tuple of (year, semester_code)
    def parse_semester(self, semester):
        year, semester_code = semester[:4], semester[4:]
        return int(year), semester_code

    def calculate_ects(self, json_grades):
        cp = 0
        for grade in json_grades:
            if grade['grade'] < 5:
                cp += grade['creditPoints']
        return cp

    def calculate_grade(self, json_grades):
        sum_grade = 0
        nr_grades = 0
        for grade in json_grades:
            if grade['grade'] < 5:
                sum_grade += grade['grade']
                nr_grades += 1
        if nr_grades == 0:
            return 0
        return sum_grade / nr_grades

    def check_internship(self, json_grades):
        internship_mod = next(
            (grade for grade in json_grades if grade["moduleNumber"] == ID_INTERNSHIP), None)
        return internship_mod is not None

    def count_fwpm(self, json_grades):
        fwpm_count = sum(1 for grade in json_grades if str(grade['moduleNumber']).startswith("99999"))
        return fwpm_count

    def transform(self, students_json_input_path, students_csv_output_path):
        try:
            students_json = pd.read_json(students_json_input_path)
        except FileNotFoundError:
            print(f"Error: Students JSON file '{students_json_input_path}' not found.")
            return
        except pd.errors.EmptyDataError:
            print(f"Error: Students JSON file '{students_json_input_path}' is empty.")
            return
        except pd.errors.ParserError:
            print(f"Error: Unable to parse data from students JSON file '{students_json_input_path}'.")
            return

        self.transform_json(students_json, students_csv_output_path)


def main():
    students_json_path = "D:/Users/Fabian/Documents/#FH/Bachelorarbeit/students_json_plus_n_semester.json"
    students_csv_path = "D:/Users/Fabian/Documents/#FH/Bachelorarbeit/studenten_transformed_V1_plus_one_minus_one_semester.csv"
    students_json_path = "D:/Users/Fabian/Documents/#FH/Bachelorarbeit/students_json.json"
    students_csv_path = "D:/Users/Fabian/Documents/#FH/Bachelorarbeit/studenten_transformed_V1_minus_one_semester.csv"

    t = Transformer()

    t.transform(students_json_path, students_csv_path)


if __name__ == "__main__":
    main()
