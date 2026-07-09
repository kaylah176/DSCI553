import json 
import os 
import sys 

from operator import add 
from pyspark.context import SparkContext 

sc = SparkContext('local[*]', 'task1')

input_file = sys.argv[1]
output_file = sys.argv[2]

read_data = sc.textFile(input_file)

# Safe parse and filter only records with the required keys
def parse_review(line):
    try:
        x = json.loads(line)
        if 'user_id' in x and 'date' in x and 'business_id' in x:
            return x
        else:
            return None
    except:
        return None

data = read_data.map(parse_review).filter(lambda x: x is not None).cache()

result = {}

# Part A: Total number of reviews
result["n_review"] = data.count()


# Part B: Total number of reviews in 2018 
reviews_2018 = data.filter(lambda x: x['date'].startswith('2018')).count()
result["n_review_2018"] = reviews_2018

# Part C: Number of distinct users who wrote reviews 
n_user = data.map(lambda x: x['user_id']).distinct().count()
result["n_user"] = n_user

# Part D: The top 10 users who wrote the largest numbers of reviews & the number of reviews they wrote 
top10_user = (data.map(lambda r: (r['user_id'], 1)) 
                 .reduceByKey(lambda a, b: a + b) 
                 .takeOrdered(10, key=lambda x: (-x[1], x[0])))
result["top10_user"] = top10_user

# Part E: The number of distinct businesses that have been reviewed 
n_business = data.map(lambda x: x['business_id']).distinct().count()
result["n_business"] = n_business

# Part F: The top 10 businesses that had the largest numbers of reviews and the number of reviews they had 
top10_business = (data.map(lambda x: (x['business_id'], 1)) 
                  .reduceByKey(lambda a, b: a + b) 
                  .takeOrdered(10, key=lambda x: (-x[1], x[0])))
result["top10_business"] = top10_business

                  
# Save output JSON
with open(output_file, 'w', encoding = "utf-8") as f:
                  json.dump(result, f, indent = 4)


