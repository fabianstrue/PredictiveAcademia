import json
from collections import defaultdict

# Load the JSON data from the file
file_path = "D:/Users/Fabian/Documents/#FH/Bachelorarbeit/students_json.json"

with open(file_path, 'r') as file:
    students_data = json.load(file)

# Initialize counters and statistics
semester_distribution = defaultdict(int)
fwpm_modules_count = 0
total_fwpm_modules = 0
students_count = len(students_data)

# Analyze each student's data
for student_id, student_info in students_data.items():
    # Update semester distribution
    current_semester = student_info['Student']['semester']
    semester_distribution[current_semester] += 1

    # Count FWPM modules
    for grade in student_info['Grades']:
        if str(grade['moduleNumber']).startswith('99999'):
            fwpm_modules_count += 1
            total_fwpm_modules += 1
sorted_semester_distribution = dict(sorted(semester_distribution.items()))

# Calculate average FWPM modules taken by students
average_fwpm_modules_per_student = total_fwpm_modules / students_count

print(f"Semester: Number of Students {sorted_semester_distribution}")
print(f"Average FWPM per Student: {average_fwpm_modules_per_student}")

module_plan_path = "C:/Users/fabia/PycharmProjects/bachelorarbeit/module_plan_bwi.json"

with open(module_plan_path, 'r') as file:
    module_plan = json.load(file)

# Initialize counters for tracking FWPM module completion
fwpm_planned_semesters = [6, 7]  # Semesters in which FWPM modules are expected to be taken
students_needing_fwpm = {6: 0, 7: 0}  # Students in or approaching 6th and 7th semesters needing FWPM
completed_fwpm_by_semester = defaultdict(int)  # Completed FWPM modules by current semester

# Analyze each student's data for FWPM completion status
for student_info in students_data.values():
    current_semester = student_info['Student']['semester']
    fwpm_completed = sum(1 for grade in student_info['Grades'] if str(grade['moduleNumber']).startswith('99999'))

    # Check if student is in or approaching FWPM semesters and has not completed expected FWPM modules
    if current_semester in fwpm_planned_semesters:
        expected_fwpm_count = 2 * fwpm_planned_semesters.index(current_semester) + 2  # 2 FWPMs expected each in 6th and 7th
        if fwpm_completed < expected_fwpm_count:
            students_needing_fwpm[current_semester] += 1

    # Track completed FWPM modules by semester
    completed_fwpm_by_semester[current_semester] += fwpm_completed
sorted_fwpm_by_semester = dict(sorted(completed_fwpm_by_semester.items()))

print(students_needing_fwpm, sorted_fwpm_by_semester)

# Initialize prediction variables
predicted_fwpm_next_semester = 0

# Step 1: Estimate for students in 6th and 7th semesters
# Assuming students in the 6th semester will aim to complete at least 2 FWPM modules if they haven't already
# Assuming students in the 7th semester will aim to complete any remaining FWPM modules up to 4
predicted_fwpm_next_semester += students_needing_fwpm[6] * 1.5
predicted_fwpm_next_semester += students_needing_fwpm[7] * 1.5

# Step 2 & 3: Adjust based on historical trends and overall progression
# Assume a proportion of students outside the 6th & 7th semesters will also take FWPM modules based on historical trends
# This can be a rough estimate based on observed completions outside the expected semesters
outside_expected_semesters_fwpm = sum(completed_fwpm_by_semester[sem] for sem in completed_fwpm_by_semester if sem not in fwpm_planned_semesters)
total_fwpm_outside_expected = outside_expected_semesters_fwpm / (students_count - (students_needing_fwpm[6] + students_needing_fwpm[7]))

# Assuming a similar proportion of students will continue to take FWPM modules in the next semester
predicted_fwpm_next_semester += int(total_fwpm_outside_expected * (students_count - (students_needing_fwpm[6] + students_needing_fwpm[7])))

print(f"Number of required FWPM: {predicted_fwpm_next_semester}")