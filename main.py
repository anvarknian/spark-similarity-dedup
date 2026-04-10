from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import Tokenizer, HashingTF, MinHashLSH

# =====================================================
# 🔧 CONFIGURATION
# =====================================================
# numFeatures (HashingTF):
# - Controls feature vector size (text representation)
# - Higher = better accuracy, but more memory
# - Suggested:
#     small data  (<10k rows):   1000–2000
#     medium      (10k–1M):      2000–5000
#     large       (>1M):         5000+
#
# numHashTables (MinHashLSH):
# - Controls similarity search quality
# - More tables = better match recall, but slower
# - Suggested:
#     fast:        2–3
#     balanced:    3–5
#     high recall: 5–10
#
# threshold (approxSimilarityJoin):
# - Jaccard distance (0 = identical, 1 = very different)
# - Lower = stricter matching
# - Suggested:
#     strict:    0.3–0.5
#     balanced:  0.5–0.7   <-- good default
#     loose:     0.7–0.9

NUM_FEATURES = 8000        # HashingTF vector size
NUM_HASH_TABLES = 4        # MinHash tables
THRESHOLD = 0.55           # similarity threshold (0 = strict, 1 = loose)
BLOCKING_COL = 0           # token index for blocking (0 = first word)

# =====================================================
# 1. Input data
# =====================================================
spark = SparkSession.builder.appName("Deduplication_10M").getOrCreate()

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

# =====================================================
# 2. Lowercase ONLY
# =====================================================
df = df.withColumn("name_clean", F.lower("name"))

# =====================================================
# 3. BLOCKING (CRITICAL FOR SCALE)
# =====================================================
df = df.withColumn(
    "block",
    F.split(F.col("name_clean"), " ").getItem(BLOCKING_COL)
)

df = df.repartition("block")

# =====================================================
# 4. Tokenization
# =====================================================
tokenizer = Tokenizer(inputCol="name_clean", outputCol="words")
words_df = tokenizer.transform(df)

# =====================================================
# 5. Feature hashing
# =====================================================
hashingTF = HashingTF(
    inputCol="words",
    outputCol="features",
    numFeatures=NUM_FEATURES
)
features_df = hashingTF.transform(words_df).cache()

# =====================================================
# 6. MinHash LSH
# =====================================================
mh = MinHashLSH(
    inputCol="features",
    outputCol="hashes",
    numHashTables=NUM_HASH_TABLES
)
model = mh.fit(features_df)

# =====================================================
# 7. Similarity join (WITH BLOCKING)
# =====================================================
similar = model.approxSimilarityJoin(
    features_df.alias("a"),
    features_df.alias("b"),
    THRESHOLD,
    distCol="distance"
).filter(
    (F.col("a.name") != F.col("b.name")) &
    (F.col("a.block") == F.col("b.block"))
)

pairs = similar.select(
    F.col("a.name").alias("name1"),
    F.col("b.name").alias("name2"),
    F.col("distance")
)

# =====================================================
# 8. Build edges
# =====================================================
edges = pairs.select(
    F.col("name1").alias("src"),
    F.col("name2").alias("dst")
).distinct()

# =====================================================
# 9. Grouping
# =====================================================
groups = edges.withColumn("group", F.least("src", "dst"))

all_nodes = groups.select(F.col("src").alias("name"), "group") \
    .union(groups.select(F.col("dst").alias("name"), "group"))

all_nodes = all_nodes.union(
    df.select(F.col("name"), F.col("name").alias("group"))
)

# =====================================================
# 10. Canonical name (shortest)
# =====================================================
canonical = all_nodes.withColumn("len", F.length("name")) \
    .orderBy("len") \
    .groupBy("group") \
    .agg(F.first("name").alias("canonical_name"))

# =====================================================
# 11. Final mapping
# =====================================================
final = all_nodes.join(canonical, "group") \
    .select("name", "canonical_name") \
    .dropDuplicates()

# =====================================================
# 12. Final grouped output
# =====================================================
grouped = final.groupBy("canonical_name") \
    .agg(F.collect_set("name").alias("all_names"))

result = grouped.withColumn(
    "similar_names",
    F.array_remove("all_names", F.col("canonical_name"))
).select("canonical_name", "similar_names")

# =====================================================
# 13. Results
# =====================================================
result.show(truncate=False)
