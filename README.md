## ENSF 612 Group Project

# Movie Recommendation System: Personalized Content Discovery Using Large Scale User–Movie Interaction Data

Group Members:
Ahmadzadeh, Pardis
Anees, Malyeka
Khan, Sobia
Itani, Hamza

All code was developed ourselves. We used pyspark functions to read in data and process it.

## Dataset: 
https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset


## How to run and reproduce results:

### Required Software Packages:
- PySpark
- Numpy 

### Steps to Run Collaborative Filtering LSH and experimental setup: 
Filename: LSH_spark_class.ipynb
1. For SparkSession, replace worker nodes in `.master("local[<worker nodes>]") \` with the number of nodes you want to run the algorithm on
2. Replace `MovieLens_data_path` in the Run Collaborative Filtering Pipeline section with the path to the MovieLens 20M ratings csv file.
3. Recommendations are generated one user at a time. To generate recommendations for a specific user, replace `user_id` in the generate recommendations section.
4. Replace num_neighbours with the number of recommendations you want to generate
5. Run the algorithm. 

To compare results for multiple users against exact cosine, we modified the code to write recommendations to a csv file.

### Steps to run Exact Cosine
