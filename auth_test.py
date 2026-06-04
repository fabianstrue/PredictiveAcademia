import requests
import json
import env
import modify_module_plan

class BearerAuth(requests.auth.AuthBase):
    def __init__(self, token):
        self.token = token

    def __call__(self, r):
        r.headers["Authorization"] = f"Bearer {self.token}"
        return r


def basic_auth_request(url, auth_values):
    try:
        response = requests.get(url, auth=auth_values)

        if response.status_code == 401:
            print("Authentication failed")
        else:
            sToken = response.headers.get("X-fhws-jwt-token")
            return sToken

    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")
        return None

def api_request(url, auth, offset):
    try:
        headers = {'Authorization': f'Bearer {auth.token}'}
        response = requests.get(url.format(offset=offset), headers=headers)

        if response.status_code == 200 and response.headers.get('content-type') == 'application/json':
            print(response.json())
        else:
            print(f"Unexpected response: {response.status_code} - {response.text}")
            print(response.headers)

    except requests.exceptions.RequestException as e:
        print(f"Unexpected response: {response.status_code} - {response.text}")
        print(response.headers)


def get_modules_in_attachment(module_url, auth, file_name):
    try:
        headers = {'Authorization': f'Bearer {auth.token}'}
        response = requests.get(module_url, headers=headers)

        if response.status_code == 200:
            modules_data = response.json()

            # Save the module plan JSON to a file
            with open(file_name, 'w', encoding='utf-8') as json_file:
                json.dump(modules_data, json_file, ensure_ascii=False, indent=4)

            print("Module plan JSON saved to " + file_name)
        else:
            print(f"Unexpected response: {response.status_code} - {response.text}")

    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")


def main():
    url_basic_auth = "https://api.fiw.fhws.de/auth/api/users/me"
    url_studies_collection = f"https://apistaging.fiw.fhws.de/fiwis2/api/sres/"
    auth_values = (env.get_user(), env.get_passwd())

    # Basic Auth Request
    s_token = basic_auth_request(url_studies_collection, auth_values)

    if s_token:

        auth = BearerAuth(s_token)

        url_studies_collection = f"https://apistaging.fiw.fhws.de/fiwis2/api/sres/"
        url_studies_details = f"https://apistaging.fiw.fhws.de/fiwis2/api/sres/3"
        url_attachments_collection = f"https://apistaging.fiw.fhws.de/fiwis2/api/sres/3/attachments"
        url_attachments_details = f"https://apistaging.fiw.fhws.de/fiwis2/api/sres/3/attachments/15"
        url_modules_collection = f"https://apistaging.fiw.fhws.de/fiwis2/api/sreattachments/5/modules/"
        url_modules_details = f"https://apistaging.fiw.fhws.de/fiwis2/api/sremodules/305"
        url_modul_collection = f"https://apistaging.fiw.fhws.de/fiwis2/api/sremodules/"
        url_modul_detail = f"https://apistaging.fiw.fhws.de/fiwis2/api/sremodules/305"
        url_students = f"https://fiwis.fiw.fhws.de/fiwis2/api/students/"
        url_faqs = f"https://apistaging.fiw.fhws.de/fiwis2/api/sres/3/faqs"

        #api_request(url_attachments_details, auth, 0)
        api_request(url_modules_collection, auth, 0)
        #json_file_name = "module_plan2.json"
        #get_modules_in_attachment(url_modules_collection, auth, json_file_name)
        #modify_module_plan.modify_module_plan(json_file_name)


if __name__ == "__main__":
    main()