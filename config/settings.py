"""
InsightPilot AI — Central Configuration
All project paths and constants are defined here.
"""

import os

# Base directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
DATABASE_PATH     = os.path.join(BASE_DIR, "data", "sales.db")
SAMPLE_CSV_PATH   = os.path.join(BASE_DIR, "data", "sample_sales.csv")

# Docs
BUSINESS_RULES_PATH = os.path.join(BASE_DIR, "docs", "business_rules.txt")

# Model output
MODEL_DIR   = os.path.join(BASE_DIR, "models")
MODEL_PATH  = os.path.join(MODEL_DIR, "revenue_prediction_model.pkl")

# Report / export output
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# App meta
APP_TITLE    = "InsightPilot AI"
APP_SUBTITLE = "Multi-Agent Business Intelligence Platform"
APP_VERSION  = "1.0.0"

# Table name in SQLite
SALES_TABLE = "sales"

# ML settings
TRAIN_TEST_SPLIT_RATIO = 0.8   # 80 % train, 20 % test
MIN_MONTHS_FOR_ML      = 4     # minimum monthly data points needed

# RAG settings
RAG_TOP_N = 5   # how many business rules to return
