import csv
import pandas as pd
from datetime import datetime
from pandas import errors
from load_config import ConfigHandler

ch = ConfigHandler()
config = ch.load_config()
ID_INTERNSHIP = config['ID_INTERNSHIP']


class Transformer:
    def __init__(self):
        self.csv_writer = None
        self.csv_file = None

    def close_csv_file(self):
        if not self.csv_file.closed:
            self.csv_file.close()

    def transform_json(self, json_file, output_csv_path):
        with open(output_csv_path, 'w', newline='') as csv_file:
            self.csv_file = open(output_csv_path, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(
                ['ID', 'Credit Points', 'Enrolled At', 'Number Of Semesters Enrolled', 'Grade', 'Internship', 'Nr. FWPM'])

        for index, student_data in json_file.items():
            self.csv_writer.writerow(self.transform_one(student_data))
        self.close_csv_file()

    def transform_one(self, student_data):
        vector = [
            student_data['Student']["id"],
            self.calculate_ects(student_data['Grades']),
            datetime.strptime(student_data['Student']["enrolledAt"], '%Y-%m-%dT%H:%M:%S'),
            student_data['Student']["semester"],
            self.calculate_grade(student_data['Grades']),
            self.check_internship(student_data['Grades']),
            self.count_fwpm(student_data['Grades'])
        ]
        return vector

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

    def write_to_csv(self, json_path, output_csv_path):
        try:
            students_json = pd.read_json(json_path)
        except FileNotFoundError:
            print(f"Error: Students JSON file '{json_path}' not found.")
            return
        except pd.errors.EmptyDataError:
            print(f"Error: Students JSON file '{json_path}' is empty.")
            return
        except pd.errors.ParserError:
            print(f"Error: Unable to parse data from students JSON file '{json_path}'.")
            return

        self.transform_json(students_json, output_csv_path)


def main():
    paths = ch.construct_full_paths(config['baseDirectory'], config['fileNamesV1'])
    students_json_path = paths["studentsJson"]
    students_csv_path = paths["studentsCsvTran"]

    t = Transformer()

    t.write_to_csv(students_json_path, students_csv_path)


if __name__ == "__main__":
    main()
