from create_students import create_csv_student, create_json_student, transform_json_to_vector, transform_json_to_vector_pre_1sem
from move_semester import move_csv_semester, move_json_semester
from load_config import ConfigHandler


def main():
    ch = ConfigHandler()
    config = ch.load_config()
    base_directory = config['presentationDirectory']
    file_names = config['fileNamesV1']

    # internhip mit median und sd äquivalent bestimmen
    paths = ch.construct_full_paths(base_directory, file_names)

    mock_data_path = paths['mockData']
    module_plan_path = paths["modulePlan"]
    extra_fwpm_path = paths["moduleExtraFwpm"]
    students_csv_path = paths['studentsCsv']
    students_json_path = paths['studentsJson']
    students_csv_path_plus_one = paths['studentsCsvPlusOneSemester']
    students_json_path_plus_one = paths['studentsJsonPlusOneSemester']
    students_csv_transformed_path = paths['studentsCsvTran']
    students_csv_path_minus_one = paths['studentsCsvTranMinusOne']
    students_csv_path_plus_one_minus_one = paths['studentsCsvTranPlusOneMinusOneSemester']

    t = transform_json_to_vector_pre_1sem.Transformer()
    p = create_json_student.StudentProcessor()
    t2 = transform_json_to_vector.Transformer()
    # First, create students in CSV format
    create_csv_student.write_to_csv(mock_data_path, students_csv_path)
    # Then, create students in JSON format
    p.write_to_json(module_plan_path, extra_fwpm_path, students_csv_path, students_json_path)
    # Transform the JSON to CSV
    t2.write_to_csv(students_json_path, students_csv_transformed_path)
    # Transform the JSON to CSV for pre-1 semester
    t.transform(students_json_path, students_csv_path_minus_one)
    # Move the semester for CSV data
    # move_csv_semester.write_to_csv(students_csv_path, students_csv_path_plus_one)
    # Move the semester for JSON data
    # move_json_semester.write_to_json(students_json_path, students_csv_path_plus_one, students_json_path_plus_one, module_plan_path, extra_fwpm_path)
    # Transform the JSON + n-Semesters to CSV for pre-1 semester
    # t.transform(students_json_path_plus_one, students_csv_path_plus_one_minus_one)


if __name__ == "__main__":
    main()
