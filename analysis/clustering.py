from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import pandas as pd
import umap
from load_config import ConfigHandler

# Configure matplotlib to use the pgf backend
plt.rcParams.update({
    "pgf.texsystem": "pdflatex",  # Change this if you use xelatex or lualatex
    "font.family": "serif",
    "text.usetex": True,
    "pgf.rcfonts": False,
})

ch = ConfigHandler()
config = ch.load_config()
paths = ch.construct_full_paths(config['baseDirectory'], config['fileNamesV1'])
data = pd.read_csv(paths["studentsCsvTranMinusOne"])
number_of_clusters = 4

# Remove students where "Number Of Semesters Enrolled" is 0
#data = data[data['Number Of Semesters Enrolled'] != 0]

# Transform "Internship" into numeric format
data['Internship'] = data['Internship'].astype(int)

# Keep 'ID', 'Nr. FWPM next Semester', and 'Enrolled At' columns separate
ids = data['ID']
enrolled_at = data['Enrolled At']
if 'Nr. FWPM next Semester' in data.columns:
    nr_fwpm_next_semester = data['Nr. FWPM next Semester']
    # Exclude 'ID', 'Nr. FWPM next Semester', and 'Enrolled At' from the features to be scaled and clustered
    data_features = data.drop(['ID', 'Nr. FWPM next Semester', 'Enrolled At'], axis=1)
else:
    data_features = data.drop(['ID', 'Enrolled At'], axis=1)

# Standardize the features
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_features)  # Exclude ID from scaling

# Determine an optimal number of clusters using the elbow method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(data_scaled)
    wcss.append(kmeans.inertia_)

# Plot the elbow graph
plt.figure(figsize=(10, 5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.grid(True)
plt.savefig('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/Clustering/ElbowMethod.pgf')
plt.show()

# Perform K-means clustering
kmeans = KMeans(n_clusters=number_of_clusters, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(data_scaled)

# Add the cluster labels to the original data (for interpretation)
data['Cluster'] = clusters

# Apply PCA to reduce the data to two principal components
pca = PCA(n_components=2)
data_pca = pca.fit_transform(data_scaled)

# Assuming 'clusters' contains your cluster assignments from KMeans
# Plot the clusters in 2D space
plt.figure(figsize=(10, 7))
for cluster in range(max(clusters) + 1):
    plt.scatter(data_pca[clusters == cluster, 0], data_pca[clusters == cluster, 1], label=f'Cluster {cluster}', s=100, edgecolor='k')
plt.title('PCA 2D Visualization of Clusters')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.savefig('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/Clustering/PCA2DClusters.pgf')
plt.show()

# Initialize t-SNE
tsne = TSNE(n_components=2, perplexity=30.0, n_iter=1000, random_state=42)

# Apply t-SNE to the scaled data
data_tsne = tsne.fit_transform(data_scaled)

# Plot the t-SNE reduced data
plt.figure(figsize=(10, 7))
for cluster in range(max(clusters) + 1):
    plt.scatter(data_tsne[clusters == cluster, 0], data_tsne[clusters == cluster, 1], label=f'Cluster {cluster}', s=50, edgecolor='k')
plt.title('t-SNE 2D Visualization of Clusters')
plt.xlabel('t-SNE Feature 1')
plt.ylabel('t-SNE Feature 2')
plt.legend()
plt.savefig('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/Clustering/TSNEClusters.pgf')
plt.show()

# Initialize UMAP
umap_model = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)

# Apply UMAP to the scaled data
data_umap = umap_model.fit_transform(data_scaled)

# Plot the UMAP reduced data
plt.figure(figsize=(10, 7))
for cluster in range(max(clusters) + 1):
    plt.scatter(data_umap[clusters == cluster, 0], data_umap[clusters == cluster, 1], label=f'Cluster {cluster}', s=50, edgecolor='k')
plt.title('UMAP 2D Visualization of Clusters')
plt.xlabel('UMAP Feature 1')
plt.ylabel('UMAP Feature 2')
plt.legend()
plt.savefig('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Bilder/Plots/Clustering/UMAPClusters.pgf')
plt.show()


numeric_cols = data.select_dtypes(include=['number'])
# Group by 'Cluster' and calculate the mean of each column
cluster_means = numeric_cols.groupby('Cluster').mean()

# Calculate the count of students in each cluster using any non-null column, here using 'ID'
cluster_counts = data.groupby('Cluster')['ID'].count().rename('Count')

# Concatenate the means and counts into one DataFrame
cluster_summary = pd.concat([cluster_means, cluster_counts], axis=1)

# Now print the cluster_summary which includes count and mean for all attributes
with pd.option_context('display.max_columns', None):
    print(cluster_summary)

overall_mean = numeric_cols.mean().rename('Overall Mean')

# Print the overall mean for all data
print("Overall Mean for all data:")
print(overall_mean)

data.to_csv('D:/Users/Fabian/Documents/#FH/Bachelorarbeit/Files/clusters.csv', index=False)
