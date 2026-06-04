import json
import os


class ConfigHandler:
    def __init__(self, config_path="C:/Users/fabia/PycharmProjects/bachelorarbeit/config.json"):
        self.config_path = config_path
        self.config_data = self.load_config()

    def load_config(self):
        try:
            with open(self.config_path, 'r') as config_file:
                return json.load(config_file)
        except FileNotFoundError:
            print(f"Configuration file {self.config_path} not found.")
            exit(1)
        except json.JSONDecodeError:
            print("Error parsing the configuration file. Please check its format.")
            exit(1)

    def construct_full_paths(self, base_directory, file_names):
        return {key: os.path.join(base_directory, value) for key, value in file_names.items()}

