import pandas as pd
import numpy as np
from scipy.stats import norm
from load_config import ConfigHandler

ch = ConfigHandler()
config = ch.load_config()


NUMBER_OF_STUDENTS = config["NUMBER_OF_STUDENTS"]
MAX_SEMESTER = config["MAX_SEMESTER"]
INTERNATIONAL_PERCENTAGE = config["INTERNATIONAL_PERCENTAGE"]
INTERNSHIP_AVG_START = config["INTERNSHIP_AVG_START"]
INTERNSHIP_SD_START = config["INTERNSHIP_SD_START"]
ects_per_semester = config["ects_per_semester"]
ects_gain_per_semester = [ects_per_semester[0]] + [ects_per_semester[i + 1] - ects_per_semester[i] for i in range(len(ects_per_semester) - 1)]
# Round the entire list at the end
ects_gain_per_semester_rounded = [round(gain, 2) for gain in ects_gain_per_semester]


def move_students_n_semesters(df, number_of_semesters=1):
    # Initialize new columns
    df["ECTS Gained"] = 0.0
    df["Semesters Gained"] = number_of_semesters
    for index, student in df.iterrows():
        original_ects = student["ECTS"]
        for semester in range(number_of_semesters):
            if student["Semester"] < MAX_SEMESTER:
                # Step 2: Increment the Semester
                df.at[index, 'Semester'] += 1

                # Step 3: Update internship status based on new semester value
                df.at[index, "Internship"] = update_internship_status(student["Internship"], student["Semester"])

                # Step 4: Update ECTS amount based on new semester
                df.at[index, "ECTS"] = calculate_ects_for_semester(student["ECTS"], student["Semester"])
        df.at[index, "ECTS Gained"] = df.at[index, "ECTS"] - original_ects
    return df


def calculate_ects_for_semester(ects, semester):
    std_dev = 5

    semester_ects = np.random.normal(ects_gain_per_semester[semester], std_dev)
    semester_ects = round(semester_ects / 2.5) * 2.5
    return ects + semester_ects


def update_internship_status(internship, semester, int_avg_start=INTERNSHIP_AVG_START, int_sd_start=INTERNSHIP_SD_START):
    if not internship:
        probability = norm.cdf(semester, loc=int_avg_start, scale=int_sd_start)
        return np.random.rand() < probability
    return internship


def write_to_csv(input_csv_path, output_csv_path):
    df = pd.read_csv(input_csv_path)
    updated_df = move_students_n_semesters(df, 1)
    # Final step save to csv
    updated_df.to_csv(output_csv_path, index=False)


def main():
    paths = ch.construct_full_paths(config['baseDirectory'], config['fileNamesV1'])
    students_input = paths["studentsCsv"]
    students_output = paths["studentsCsvPlusOneSemester"]
    write_to_csv(students_input, students_output)


if __name__ == "__main__":
    main()
