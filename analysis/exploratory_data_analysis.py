import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

plt.rcParams.update({
    "pgf.texsystem": "pdflatex",  # Change this if you use xelatex or lualatex
    "font.family": "serif",
    "text.usetex": True,
    "pgf.rcfonts": False,
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
})

# Load the data
file_path = 'D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Files/students_V1_transformed_minus_one_semester.csv'
data = pd.read_csv(file_path)

# Remove students where "Number Of Semesters Enrolled" is 0
data = data[data['Number Of Semesters Enrolled'] != 0]
data_features = data.drop(['ID', 'Enrolled At'], axis=1)

pd.set_option('display.max_columns', None)
# Descriptive statistics
print("\nDescriptive statistics:")
print(data_features.describe())

# Correlation Analysis
correlation_matrix = data_features.corr()
print("\nCorrelation matrix:")
print(correlation_matrix)

# Plotting the Correlation Heatmap
plt.figure(figsize=(12, 8))
heatmap = sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5, center=0, cbar=False, linecolor='black')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/Exploration/CorrelationHeatmap.pgf')
plt.show()

# Save the heatmap to a file
heatmap.figure.savefig('correlation_heatmap.png')

