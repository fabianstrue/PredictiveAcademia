import json


def modify_module_plan(json_file_path):
    # Read the existing JSON file
    with open(json_file_path, 'r', encoding='utf-8') as json_file:
        module_plan_data = json.load(json_file)

    total_weighted_credit_points = 0
    total_actual_factor = 0
    for module in module_plan_data:
        module.pop("actualFactor")
        module.pop("columnInStudyPlan")
        module.pop("examDuration")
        module.pop("finalGrade")
        module.pop("footnoteUrl")
        module.pop("gradeFactor")
        module.pop("language")
        module.pop("nameGerman")
        module.pop("prerequisiteAccordingToSer")
        module.pop("self")
        module.pop("sws")
        module.pop("typeOfClass")
        module.pop("typeOfExam")

    print(total_weighted_credit_points, total_actual_factor)

    # Save the updated JSON content back to the file
    with open(json_file_path, 'w', encoding='utf-8') as json_file:
        json.dump(module_plan_data, json_file, ensure_ascii=False, indent=4)

    print("Module plan JSON modified and saved.")

if __name__ == "__main__":
    json_file_path = 'module_plan.json'

    modify_module_plan(json_file_path)