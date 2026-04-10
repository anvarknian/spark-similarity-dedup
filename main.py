from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import Tokenizer, HashingTF, MinHashLSH

# -------------------------------
# 0. Spark session
# -------------------------------
spark = SparkSession.builder.appName("Deduplication").getOrCreate()

# -------------------------------
# 1. Input data
# -------------------------------
data = [
    ("apple inc",),
    ("apple incorporated",),
    ("apple",),
    ("apple usa",),
    ("apple miami",),
    ("google llc",),
    ("google inc",),
    ("google",),
    ("google california",),
    ("microsoft corp",),
    ("microsoft corporation",),
    ("microsoft",),
    ("amazon inc",),
    ("amazon",),
    ("amazon web services",)
]

df = spark.createDataFrame(data, ["name"])

print("=== INPUT DATA ===")
df.show(truncate=False)

# -------------------------------
# 2. LOWERCASE ONLY (no cleaning)
# -------------------------------
df_clean = df.withColumn(
    "name_clean",
    F.lower("name")
)

# -------------------------------
# 3. Tokenization
# -------------------------------
tokenizer = Tokenizer(inputCol="name_clean", outputCol="words")
words_df = tokenizer.transform(df_clean)

# -------------------------------
# 4. Feature hashing
# -------------------------------
hashingTF = HashingTF(
    inputCol="words",
    outputCol="features",
    numFeatures=2000
)
features_df = hashingTF.transform(words_df)

# -------------------------------
# 5. MinHash LSH
# -------------------------------
mh = MinHashLSH(
    inputCol="features",
    outputCol="hashes",
    numHashTables=3
)
model = mh.fit(features_df)

# -------------------------------
# 6. Similarity join (WITH distance)
# -------------------------------
similar = model.approxSimilarityJoin(
    features_df,
    features_df,
    0.6,
    distCol="distance"
)

pairs = similar.filter(
    F.col("datasetA.name") != F.col("datasetB.name")
).select(
    F.col("datasetA.name").alias("name1"),
    F.col("datasetB.name").alias("name2"),
    F.col("distance")
)

# -------------------------------
# 7. Build edges
# -------------------------------
edges = pairs.select(
    F.col("name1").alias("src"),
    F.col("name2").alias("dst")
).distinct()

# -------------------------------
# 8. Grouping (simple clustering)
# -------------------------------
groups = edges.withColumn("group", F.least("src", "dst"))

all_nodes = groups.select(F.col("src").alias("name"), "group") \
    .union(groups.select(F.col("dst").alias("name"), "group"))

# include isolated nodes
all_nodes = all_nodes.union(
    df.select(F.col("name"), F.col("name").alias("group"))
)

# -------------------------------
# 9. Canonical name (shortest)
# -------------------------------
canonical = all_nodes.withColumn("len", F.length("name")) \
    .orderBy("len") \
    .groupBy("group") \
    .agg(F.first("name").alias("canonical_name"))

# -------------------------------
# 10. Best distance per name
# -------------------------------
best_distance = pairs.groupBy("name1") \
    .agg(F.min("distance").alias("distance")) \
    .withColumnRenamed("name1", "name")

# -------------------------------
# 11. Final mapping
# -------------------------------
final = all_nodes.join(canonical, "group") \
    .join(best_distance, "name", "left") \
    .withColumn("distance", F.coalesce("distance", F.lit(0.0))) \
    .select("name", "canonical_name", "distance") \
    .dropDuplicates()

# -------------------------------
# 12. Results
# -------------------------------
print("=== FINAL MAPPING ===")
final.orderBy("canonical_name").show(truncate=False)

print("=== DEDUPLICATED VALUES ===")
final.select("canonical_name").dropDuplicates().show()
