import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

spark = SparkSession.builder.getOrCreate()
model = PipelineModel.load("spark_nlp_model")

st.title("Sentiment Analyzer")

text = st.text_area("Enter text:")

if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Enter text")
    else:
        df = spark.createDataFrame([{"text": text}])
        result = model.transform(df)

        pred = result.select("class.result").collect()[0][0][0]

        if pred == "pos":
            st.success(" Positive")
        else:
            st.error(" Negative")
