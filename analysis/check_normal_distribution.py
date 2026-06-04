import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import shapiro, probplot
import seaborn as sns
import time_to_intership
from scipy import stats
from pathlib import Path
from scipy.stats import boxcox


def transform_and_check_normality(df, column_name, filename):
    # Original data
    original_data = df[column_name]

    # Squared Transformation
    squared_transformed = np.square(original_data)

    # Plotting and testing normality
    transformations = {
        'Original': original_data,
        'Squared Transformed': squared_transformed
    }

    results = {}

    for name, data in transformations.items():
        if data is not None:
            stat, p = shapiro(data)
            results[name] = {'Shapiro-Wilk Stat': stat, 'p-value': p}

            plt.figure(figsize=(12, 6))
            plt.subplot(1, 2, 1)
            sns.histplot(data, kde=True)
            plt.title(f'Histogram of {name}')
            plt.subplot(1, 2, 2)
            probplot(data, dist="norm", plot=plt)
            plt.title(f'Q-Q Plot of {name}')
            plt.tight_layout()
            plt.savefig(f"{filename}{name}.png")
            plt.close()

    return results


# Configure matplotlib to use the pgf backend
plt.rcParams.update({
    "pgf.texsystem": "pdflatex",  # Change this if you use xelatex or lualatex
    "font.family": "serif",
    "text.usetex": True,
    "pgf.rcfonts": False,
})

def preprocess_grades(grades_list):
    # Filter out non-numeric entries
    grades_list = [line.strip() for line in grades_list if not line.strip().startswith('K')]
    grades_list = [float(grade) for grade in grades_list]
    grades_df = pd.DataFrame(grades_list, columns=['Grade'])
    return grades_df


def preprocess_ects_semester(ects_semester):
    data_by_semester = {}

    for line in ects_semester:
        parts = line.split(',')
        date_str = parts[0].split('T')[0].strip().replace('" date:', '')  # Clean date string
        semester_key = date_str[:4]  # For simplicity, using the year as the semester key
        pts_str = parts[1].split(':')[1].strip()  # Extract points
        pts = int(pts_str.split()[0])  # Convert points to integer

        if semester_key not in data_by_semester:
            data_by_semester[semester_key] = []
        data_by_semester[semester_key].append([date_str, pts])

    # Sort the dictionary by keys (semester) and convert each list of data into a DataFrame
    sorted_semester_keys = sorted(data_by_semester.keys())
    dfs = [pd.DataFrame(data_by_semester[key], columns=['Date', 'CP']) for key in sorted_semester_keys]

    return dfs


def calc_stats(df, column_name):
    """
    Calculate mean and standard deviation of a specified column in a DataFrame.

    Parameters:
    - df: pandas DataFrame containing the data.
    - column_name: string specifying the column to calculate statistics for.

    Returns:
    - mean: Mean of the specified column.
    - std_dev: Standard deviation of the specified column.
    """
    mean = df[column_name].mean()
    std_dev = df[column_name].std()
    return mean, std_dev


def plot_df(df, column_name, filename):
    """
    Plot a histogram and Q-Q plot for a specified column in a DataFrame.

    Parameters:
    - df: pandas DataFrame containing the data.
    - column_name: string specifying the column to plot.
    """
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    sns.histplot(df[column_name], kde=True)
    plt.title(f'Histogram of {column_name}')
    plt.subplot(1, 2, 2)
    stats.probplot(df[column_name], dist="norm", plot=plt)
    plt.title(f'Q-Q Plot of {column_name}')
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    plt.close()

def check_normal_distribution(df, column_name, filename):
    # Statistical Values
    mean_grade, std_dev_grade = calc_stats(df, column_name)
    # Shapiro-Wilk test
    stat, p = shapiro(df[column_name])
    # Histogram and Q-Q Plot
    plot_df(df, column_name, filename)
    # Print results
    print(f"Mean {column_name}: {mean_grade}, Standard Deviation: {std_dev_grade}\n"
          f"Shapiro-Wilk results: stat: {stat}, p: {p}")


def main():
    grades_file_path = 'D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Daten von Schleif/avg_grades_per_student.txt'
    internship_file_path = Path(r'D:\Users\Fabian\Documents\#FH\Bachelorarbeit\praxis_semester.txt')
    ects_semester_file_path = Path(r'D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Daten von Schleif/credit_pts_overall.txt')
    grades_synthetic_path = Path("D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Files/students_V1_transformed_minus_one_semester.csv")
    # Directly read the file and filter out invalid entries before converting to float
    with open(grades_file_path, 'r') as file:
        grades_list = file.readlines()
        grades_df = preprocess_grades(grades_list)
    check_normal_distribution(grades_df, "Grade", f"D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/PlotsForGrades.pgf")

    internship_df = pd.DataFrame(time_to_intership.calc_semester_durations(internship_file_path), columns=['Internship Start Semester'])
    check_normal_distribution(internship_df, "Internship Start Semester", f"D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/PlotsForInternshipStart.pgf")

    #internship_df['Internship Start Semester'] = round(internship_df['Internship Start Semester'])
    #print(internship_df['Internship Start Semester'].value_counts())

    with open(ects_semester_file_path, 'r') as file:
        ects_semesters_df = preprocess_ects_semester(file)
    for index, semester_df in enumerate(ects_semesters_df):
        print(f"Date: {semester_df["Date"][0]} Count of Students: {len(semester_df)}")
        transform_and_check_normality(semester_df, "CP", f"D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/TransformedPlotsForCpSemester{semester_df["Date"][0]}")
        check_normal_distribution(semester_df, "CP", f"D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/PlotsForCpSemester{semester_df["Date"][0]}.pgf")


    #syn_grades = pd.read_csv(grades_synthetic_path)
    #syn_grades = syn_grades[syn_grades['Grade'] != 0]
    #check_normal_distribution(syn_grades, "Grade")


if __name__ == "__main__":
    main()
