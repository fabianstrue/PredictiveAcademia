import time_to_intership
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm
from load_config import ConfigHandler
import random

internship_file_path = Path(r'D:\Users\Fabian\Documents\#FH\Bachelorarbeit\praxis_semester.txt')
ch = ConfigHandler()
config = ch.load_config()
paths = ch.construct_full_paths(config['baseDirectory'], config['fileNamesV1'])

NUMBER_OF_STUDENTS = config["NUMBER_OF_STUDENTS"]
MAX_SEMESTER = config["MAX_SEMESTER"]
INTERNATIONAL_PERCENTAGE = config["INTERNATIONAL_PERCENTAGE"]
ects_per_semester = config["ects_per_semester"]
INTERNSHIP_AVG_START, INTERNSHIP_SD_START = time_to_intership.calc_inter_stat_values(internship_file_path)
INTERNSHIP_PROBABILITIES = [number / config["INTERNSHIP_COUNT"] for number in config["INTERNSHIP_DISTRIBUTION"]]
GRADE_AVG = config["GRADE_AVERAGE"]
GRADE_SD = config["GRADE_SD"]

def create_grade(mean, sd, mini=1, maxi=5):
    nums = []
    while len(nums) < NUMBER_OF_STUDENTS:
        grade = random.normalvariate(mean, sd)
        grade = max(mini, min(maxi, grade))
        if grade > 4:
            grade = 5
        nums.append(round(grade, 2))
    return nums


def create_semester(max_semester=11):
    semester_distribution = [0.9 ** i / sum(0.9 ** j for j in range(max_semester)) for i in range(max_semester)]

    nums = [i + 1 for i in range(max_semester) for _ in range(int(NUMBER_OF_STUDENTS * semester_distribution[i]))]

    while len(nums) < NUMBER_OF_STUDENTS:
        nums.append(random.choice(range(1, max_semester + 1)))
    random.shuffle(nums)
    return nums


# Matrikelnummer generieren
def create_mat_num():
    mat_num_list = [*range(5020000, 5021000)]
    random.shuffle(mat_num_list)
    return mat_num_list


# International generieren
def create_international():
    bool_list = [False] * int(NUMBER_OF_STUDENTS * (1 - INTERNATIONAL_PERCENTAGE)) + \
                [True] * int(NUMBER_OF_STUDENTS * INTERNATIONAL_PERCENTAGE)
    random.shuffle(bool_list)
    return bool_list


def is_internship_done_norm_dis(semester_list, avg_start, sd_start):
    """
    This function will calculate if the internship is done for a list of students, represented by their semester.

    Parameters:
    - semester_list: List of integers thar are the current semester of students
    - avg_start: Statistical average of start semester for internship
    - sd_start: Statistical standard deviation of start semester for internship

    Returns:
    Boolean List: True if the internship is done else false
    """
    semesters = list(range(1, MAX_SEMESTER + 1))
    is_done_list = []
    probabilities = [norm.cdf(s, loc=avg_start, scale=sd_start) for s in semesters]
    for student in semester_list:
        is_done_list.append(np.random.rand() < probabilities[student-1])
    return is_done_list


def is_internship_done_act_dis(semester_list):
    """
    This function will calculate if the internship is done for a list of students, represented by their semester.

    Parameters:
    - semester_list: List of integers thar are the current semester of students

    Returns:
    Boolean List: True if the internship is done else false
    """
    is_done_list = []
    stacked_probabilities = np.cumsum(INTERNSHIP_PROBABILITIES)
    for student in semester_list:
        is_done_list.append(np.random.rand() < stacked_probabilities[student-1])
    return is_done_list


def create_k_number():
    k_number_list = [*range(50200, 51200)]
    random.shuffle(k_number_list)
    for i in range(len(k_number_list)):
        k_number_list[i] = "k" + str(k_number_list[i])
    return k_number_list


def create_ects_on_semester(semester_list):
    ects = []

    for semester in semester_list:
        semester_credits = ects_per_semester[semester-1]
        std_dev = 5

        semester_ects = np.random.normal(semester_credits, std_dev)
        semester_ects = round(semester_ects/2.5)*2.5

        ects.append(semester_ects)
    return ects


def write_to_csv(mock_data_path, output_path):
    mock_df = pd.read_csv(mock_data_path)
    student_data = mock_df.copy()
    student_data = student_data.head(NUMBER_OF_STUDENTS)
    #student_data["Matrikelnummer"] = create_mat_num()
    student_data["Semester"] = create_semester()
    student_data["International"] = create_international()
    student_data["Internship"] = is_internship_done_act_dis(student_data["Semester"])
    #student_data["K-Nummer"] = create_k_number()
    student_data["ECTS"] = create_ects_on_semester(student_data["Semester"])
    student_data["Average Grade"] = create_grade(GRADE_AVG, GRADE_SD)
    student_data['id'] = range(1, NUMBER_OF_STUDENTS+1)

    student_data.to_csv(output_path, index=False)


def main():
    write_to_csv(paths["mockData"], paths["studentsCsv"])


if __name__ == "__main__":
    main()
