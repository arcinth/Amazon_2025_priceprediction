# Smart Product Pricing Challenge - ML Project

## Overview
This project focuses on predicting the **optimal price of products** in an e-commerce marketplace based on product details such as title, description, item pack quantity, and more. The goal is to build a machine learning solution that captures the complex relationship between product attributes and pricing.

The project was completed as part of the **ML Challenge 2025**, using a dataset of 75k training products and 75k test products.

---

## Dataset
- **train.csv**: Contains product details along with the price (target variable).  
- **test.csv**: Contains product details without the price; used for generating predictions.  
- **Note**: Original dataset files are **not included** in the GitHub repository due to size/privacy. A small sample can be provided for demonstration purposes.

**Columns include**:
- `sample_id`: Unique identifier for each product  
- `catalog_content`: Concatenated title, description, and pack information  
- `image_link`: URL of product image  
- `price`: Target variable (only in train.csv)  

---

## Approach

### 1. Data Preprocessing
- **Text Cleaning**: Converted all text to lowercase, removed special characters, and extra spaces.  
- **Item Pack Quantity**: Extracted pack quantity from product descriptions using regex.  
- **Unit Conversion**: Converted product units to a base unit (ml or g) to calculate total quantity.  
- **Missing Values**: Filled missing quantities with defaults and handled inconsistent entries.

### 2. Feature Engineering
- **Numeric Features**:
  - `item_pack_quantity`
  - `per_unit_ml_or_g`
  - `total_quantity` = per unit × pack quantity
- **Text Features**:
  - Used `SentenceTransformer` to generate embeddings from `catalog_content`.
- **Image Features (optional)**:
  - Images can be processed for visual features, though not used in the current LightGBM model.

### 3. Modeling
- Used **LightGBM regression** to predict prices.
- Data split into **80% training** and **20% validation**.  
- **Hyperparameters**:
  - Learning rate: 0.05  
  - Number of leaves: 31  
  - Early stopping rounds: 50  
- **Predictions** ensured to be **positive floats**.

### 4. Evaluation
- **Metrics Used**:
  - RMSE (Root Mean Squared Error) on validation set
  - SMAPE (Symmetric Mean Absolute Percentage Error)  
    Formula:
    \[
    SMAPE = \frac{1}{n} \sum \frac{|predicted - actual|}{(|predicted| + |actual|)/2} \times 100\%
    \]  
- **Goal**: Minimize SMAPE to achieve better leaderboard ranking.

---

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ML_Challenge_2025.git
cd ML_Challenge_2025
