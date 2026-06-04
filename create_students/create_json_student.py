import json
import os
import pandas as pd
import random
import numpy as np
from pandas import errors
from datetime import datetime
from dateutil.relativedelta import relativedelta
from load_config import ConfigHandler

ch = ConfigHandler()
config = ch.load_config()
ID_INTERNSHIP = config['ID_INTERNSHIP']


class StudentProcessor:
    def __init__(self):
        self.student_id_counter = 1

    def assign_modules(self, credit_points, semester, enrolled_at, student_internship, grade, module_plan,
                       extra_FWPM_modules, move=False, nr_semester_shift=0, cp_shift=0, completed_modules=None):
        # Add all modules to remaining_modules
        remaining_modules = self.assign_all_from_moduleplan(module_plan, grade)
        # Declare variables
        if completed_modules is None:
            completed_modules = []
        completion_date = datetime.strptime(enrolled_at, "%Y-%m-%dT%H:%M:%S")
        available_credit_points = 0
        credit_points_per_semester = credit_points / semester
        # If used by move_json_semester.py this path needs to be taken
        if move:
            remaining_modules = [module for module in remaining_modules if
                                 module["moduleNumber"] not in [completed_module["moduleNumber"] for completed_module in
                                                                completed_modules]]
            semester = nr_semester_shift
            credit_points = cp_shift
            completion_date += relativedelta(months=6 * (semester + 1))

        # Set the number of FWPM the Student will do
        remaining_modules.extend(self.add_FWPM(credit_points_per_semester, grade, extra_FWPM_modules, completion_date))

        # Sort module_plan by semester
        remaining_modules = sorted(remaining_modules, key=lambda x: int(x["expectedSemester"]))
        remaining_modules = self.shuffle_modules(remaining_modules)

        # If internship is not done remove it from remaining_modules
        if not student_internship:
            remaining_modules.remove(
                next((module for module in remaining_modules if module["moduleNumber"] == ID_INTERNSHIP)))

        # Assign modules for every Semester
        for current_semester in range(1, semester + 1):
            available_credit_points += credit_points_per_semester
            total_assigned_credit_points = sum(module["creditPoints"] for module in completed_modules)
            cp_before_int = self.calculate_cp_before_internship(remaining_modules)
            # print("total_assigned_cp: ", total_assigned_credit_points, "available_cp: ", available_credit_points)

            # If internship will fall into this semester
            if student_internship and available_credit_points > cp_before_int:
                internship_mod = next(
                    (module for module in remaining_modules if module["moduleNumber"] == ID_INTERNSHIP), None)
                # print(f"CP before Int: {cp_before_int}")
                if cp_before_int <= 15:
                    if internship_mod and total_assigned_credit_points + internship_mod["creditPoints"] < credit_points:
                        assigned_modules, remaining_modules, available_credit_points = self.assign_internship_module(
                            available_credit_points, remaining_modules, completed_modules, completion_date)
                else:
                    # Move the internship module to first position in the next semester
                    if internship_mod:
                        remaining_modules.remove(internship_mod)
                        remaining_modules.insert(
                            self.count_completable_modules_without_int(available_credit_points, remaining_modules) - 1,
                            internship_mod)
            # Assign modules until no more cp re available
            assigned_modules, remaining_modules, available_credit_points = self.assign_other_modules(
                available_credit_points, remaining_modules, completed_modules,
                completion_date, grade)
            completion_date += relativedelta(months=6)

        return completed_modules

    def assign_all_from_moduleplan(self, module_plan, grade):
        """
        This function will append all modules from a moduleplan to a list.

        Parameters:
        - module_plan: a moduleplan in json format with the attributes: nameEnglish, id, lpSemester and creditPoints.
        - grade: the average grade of the student

        Returns:
        List with all modules
        """
        assigned_modules = []
        for module in module_plan:
            assigned_modules.append({
                "grade": self.calculate_grade(grade),
                "moduleName": module["nameEnglish"],
                "moduleNumber": module["id"],
                "semester": {},
                "expectedSemester": module["lpSemester"],
                "completed_at": {},
                "creditPoints": module["creditPoints"]
            })
        return assigned_modules

    def shuffle_modules(self, lst):
        shuffled_list = lst.copy()
        random_offsets = list(range(-5, 6))
        random.shuffle(random_offsets)

        for i in range(len(shuffled_list)):
            offset = random.randint(-5, 5)
            new_index = i + offset

            if 0 <= new_index < len(shuffled_list):
                shuffled_list[i], shuffled_list[new_index] = shuffled_list[new_index], shuffled_list[i]
            elif new_index > len(shuffled_list):
                new_index = len(shuffled_list) - 1
                shuffled_list[i], shuffled_list[new_index] = shuffled_list[new_index], shuffled_list[i]
                # shuffled_list[i] = lst[len(shuffled_list) - 1]
            else:
                new_index = 0
                shuffled_list[i], shuffled_list[new_index] = shuffled_list[new_index], shuffled_list[i]
                # shuffled_list[i] = lst[0]

        return shuffled_list

    def calculate_extra_fwpm_count(self, credit_points_per_semester, grade):
        very_good_student_max_grade = 1.3
        good_student_max_grade = 1.8
        bad_student_min_grade = 3.2
        good_student_min_cpps = 30
        extra_fwpm_count = random.choices([2, 1, 0], weights=[3, 10, 87], k=1)[0]
        greatness_score = 0
        if credit_points_per_semester > good_student_min_cpps:
            greatness_score += 1
        if grade < very_good_student_max_grade:
            greatness_score += 2
        elif grade < good_student_max_grade:
            greatness_score += 1
        elif grade > bad_student_min_grade:
            greatness_score += -1
        x = abs(greatness_score)
        extra_fwpm_count += np.random.normal(loc=x, scale=0.5 * x)
        extra_fwpm_count = min(max(int(extra_fwpm_count), 0), 5)
        return extra_fwpm_count

    def add_FWPM(self, credit_points_per_semester, grade, extra_FWPM_modules, date):
        extra_fwpms = []

        extra_fwpm_count = self.calculate_extra_fwpm_count(credit_points_per_semester, grade)

        for index in range(extra_fwpm_count):
            if index < len(extra_FWPM_modules):
                module_to_assign = extra_FWPM_modules[index]
                extra_fwpms.append({
                    "grade": self.calculate_grade(grade),
                    "moduleName": module_to_assign["nameEnglish"],
                    "moduleNumber": module_to_assign["id"],
                    "semester": {},
                    "expectedSemester": module_to_assign["lpSemester"],
                    "completed_at": {},
                    "creditPoints": module_to_assign["creditPoints"]})
        return extra_fwpms

    def count_completable_modules_without_int(self, available_credit_points, remaining_modules):
        count = 0
        # Create a copy of remaining_modules without the internship module
        remaining_modules_c = [module for module in remaining_modules if module["moduleNumber"] != ID_INTERNSHIP]
        for module in remaining_modules_c:
            if available_credit_points >= module["creditPoints"]:
                count += 1
                available_credit_points -= module["creditPoints"]
            else:
                break  # Stop if there are not enough credit points for the next module

        return count

    def calculate_cp_before_internship(self, remaining_modules):
        sum_cp = 0
        for module in remaining_modules:
            if module["moduleNumber"] != ID_INTERNSHIP:
                sum_cp += module["creditPoints"]
            else:
                break
        return sum_cp

    def calculate_cp_before_date(self):
        return 1

    def calculate_grade(self, mean, sd=1, mini=1, maxi=5):
        grade = random.normalvariate(mean, sd)
        grade = max(mini, min(maxi, grade))

        # Round to thirds
        rounded_grade = round(grade * 3) / 3
        # (grade > 4) = failed = 5.0
        if rounded_grade > 4:
            rounded_grade = 5

        return rounded_grade

    def move_internship_to_front(self, remaining_modules):
        internship_module = next((module for module in remaining_modules if module["moduleNumber"] == ID_INTERNSHIP),
                                 None)
        if internship_module:
            remaining_modules.remove(internship_module)
            remaining_modules.insert(0, internship_module)

    def assign_internship_module(self, available_credit_points, remaining_modules, completed_modules, completion_date):
        internship_module = next((module for module in remaining_modules if module["moduleNumber"] == ID_INTERNSHIP),
                                 None)
        if internship_module:
            completed_modules.append(self.assign_one_module(internship_module, 0, completion_date))
            available_credit_points -= internship_module["creditPoints"]
            remaining_modules.remove(internship_module)

        return completed_modules, remaining_modules, available_credit_points

    def assign_fwpm_module(self, available_credit_points, remaining_modules, completed_modules, completion_date):
        next_fwpm = next((module for module in remaining_modules if str(module["moduleNumber"]).startswith("99999")),
                         None)

        if next_fwpm:
            completed_modules.append(self.assign_one_module(next_fwpm, 0, completion_date))
            available_credit_points -= next_fwpm["creditPoints"]
            remaining_modules.remove(next_fwpm)

        return completed_modules, remaining_modules, available_credit_points

    def assign_other_modules(self, available_credit_points, remaining_modules, completed_modules, completion_date,
                             grade):
        for module in remaining_modules[:]:
            # print(f"Available CP: {available_credit_points}, Module CP: {module['creditPoints']}, Module: {module['moduleName']}")
            if available_credit_points >= module["creditPoints"]:
                completed_modules.append(self.assign_one_module(module, grade, completion_date))
                available_credit_points -= module["creditPoints"]
                remaining_modules.remove(module)
            else:
                break

        return completed_modules, remaining_modules, available_credit_points

    def assign_one_module(self, module, grade, completion_date):

        module_to_assign = {
            "grade": self.calculate_grade(grade),
            "moduleName": module["moduleName"],
            "moduleNumber": module["moduleNumber"],
            "semester": self.date_to_semester(completion_date),
            "expectedSemester": module["expectedSemester"],
            "completed_at": completion_date.isoformat(),
            "creditPoints": module["creditPoints"]
        }

        return module_to_assign

    def calculate_enrollment_date(self, student_semester):
        start_date_help = datetime.now() - relativedelta(months=student_semester * 6)
        if 4 <= start_date_help.month < 10:
            return start_date_help.replace(month=10, day=1, hour=12, minute=0, second=0, microsecond=0).isoformat()
        else:
            return start_date_help.replace(month=4, day=1, hour=12, minute=0, second=0, microsecond=0).isoformat()

    def date_to_semester(self, date_time):
        year = date_time.year
        month = date_time.month

        # Define the mapping of months to two-letter codes
        month_codes = {10: "ws", 4: "ss"}  # Add more months if needed
        # Get the two-letter code based on the month
        month_code = month_codes.get(month, "")
        # Combine the year and month code to form the desired string
        result_string = f"{year}{month_code}"

        return result_string

    def create_student_json(self, student_row, module_plan, extra_FWPM_modules, move=False, completed_modules=None):

        # Extract student information
        total_credit_points = student_row["ECTS"]
        student_semester = student_row["Semester"]
        student_internship = student_row["Internship"]
        student_grade = student_row["Average Grade"]
        enrolled_at = self.calculate_enrollment_date(student_semester)

        if move and completed_modules:
            cp_shift = student_row["ECTS Gained"]
            semester_shift = student_row["Semesters Gained"]
            student_id = student_row["id"]
            # Assign modules based on credit points and semester compatibility
            assigned_modules = self.assign_modules(total_credit_points, student_semester, enrolled_at,
                                                   student_internship,
                                                   student_grade, module_plan, extra_FWPM_modules, True,
                                                   semester_shift, cp_shift, completed_modules)
        else:
            student_id = self.student_id_counter
            self.student_id_counter += 1
            # Assign modules based on credit points and semester compatibility
            assigned_modules = self.assign_modules(total_credit_points, student_semester, enrolled_at,
                                                   student_internship, student_grade, module_plan, extra_FWPM_modules)

        # Create the final JSON structure for the student
        student_json = {
            str(student_id): {
                "Student": {
                    "creditPoints": total_credit_points,
                    "enrolledAt": enrolled_at,
                    "id": student_id,  # Add other student attributes as needed
                    "semester": student_semester,
                },
                "Grades": assigned_modules
            }
        }

        return student_json

    def write_to_json(self, module_plan_path, extra_FWPM_path, students_csv_path, students_json_path):
        try:
            with open(module_plan_path, 'r') as module_plan_file:
                module_plan_json = json.load(module_plan_file)
        except FileNotFoundError:
            print(f"Error: Module plan file '{module_plan_path}' not found.")
            return
        except json.JSONDecodeError:
            print(f"Error: Unable to decode JSON from module plan file '{module_plan_path}'.")
            return

        try:
            with open(extra_FWPM_path, 'r') as extra_FWPM_file:
                extra_FWPM_json = json.load(extra_FWPM_file)
        except FileNotFoundError:
            print(f"Error: Module plan file '{extra_FWPM_path}' not found.")
            return
        except json.JSONDecodeError:
            print(f"Error: Unable to decode JSON from module plan file '{extra_FWPM_path}'.")
            return

        try:
            students_csv = pd.read_csv(students_csv_path)
        except FileNotFoundError:
            print(f"Error: Students CSV file '{students_csv_path}' not found.")
            return
        except pd.errors.EmptyDataError:
            print(f"Error: Students CSV file '{students_csv_path}' is empty.")
            return
        except pd.errors.ParserError:
            print(f"Error: Unable to parse data from students CSV file '{students_csv_path}'.")
            return

        students_json = {}
        for index, student_row in students_csv.iterrows():
            student_json = self.create_student_json(student_row, module_plan_json, extra_FWPM_json)
            students_json.update(student_json)

        with open(students_json_path, 'w') as students_json_file:
            json.dump(students_json, students_json_file, indent=2)


def main():
    paths = ch.construct_full_paths(config['baseDirectory'], config['fileNamesV1'])
    module_plan_path = paths["modulePlan"]
    extra_fwpm_path = paths["moduleExtraFwpm"]
    students_json_path = paths["studentsJson"]
    students_csv_path = paths["studentsCsv"]

    p = StudentProcessor()
    p.write_to_json(module_plan_path, extra_fwpm_path, students_csv_path, students_json_path)


if __name__ == "__main__":
    main()
