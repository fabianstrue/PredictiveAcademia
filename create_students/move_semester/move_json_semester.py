import pandas as pd
import json
from create_students import create_json_student
from load_config import ConfigHandler

ch = ConfigHandler()
config = ch.load_config()
processor = create_json_student.StudentProcessor()


def load_csv_as_dataframe(csv_path):
    return pd.read_csv(csv_path)


def load_json_as_dict(json_path):
    with open(json_path, 'r') as file:
        return json.load(file)


def save_dict_as_json(data, json_path):
    with open(json_path, 'w') as file:
        json.dump(data, file, indent=4)


def move_students_n_semesters(csv_students, json_students, module_plan, extra_fwpm_modules):
    if len(csv_students) == len(json_students):
        for index, csv_student in csv_students.iterrows():
            student_id = str(csv_student['id'])
            if student_id in json_students:
                # 1. Edit student data
                # 1.1. Change CP
                json_students[student_id]['Student']['creditPoints'] = csv_student['ECTS']
                # 1.2. Change semester
                json_students[student_id]['Student']['semester'] = csv_student['Semester']
                # 2. Add grades
                updated_student_json = processor.create_student_json(csv_student, module_plan, extra_fwpm_modules, True,
                                                                     json_students[student_id]["Grades"])
                json_students[student_id]['Grades'] = updated_student_json[student_id]['Grades']
        return json_students
    else:
        print(f" Files have different number of students. CSV: {len(csv_students)}, JSON: {len(json_students)}")


def write_to_json(input_json_path, input_csv_path, output_json_path, module_plan_path, extra_fwpm_path):
    csv_students = load_csv_as_dataframe(input_csv_path)
    json_students = load_json_as_dict(input_json_path)
    module_plan = load_json_as_dict(module_plan_path)
    extra_fwpm_modules = load_json_as_dict(extra_fwpm_path)

    moved_students = move_students_n_semesters(csv_students, json_students, module_plan, extra_fwpm_modules)
    save_dict_as_json(moved_students, output_json_path)


def main():
    paths = ch.construct_full_paths(config['baseDirectory'], config['fileNamesV1'])

    module_plan_path = paths["modulePlan"]
    extra_fwpm_path = paths["moduleExtraFwpm"]
    input_csv_path = paths["studentsCsvPlusOneSemester"]
    input_json_path = paths["studentsJson"]
    output_json_path = paths["studentsJsonPlusOneSemester"]

    write_to_json(input_json_path, input_csv_path, output_json_path, module_plan_path, extra_fwpm_path)


if __name__ == "__main__":
    main()
