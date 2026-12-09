# SmartCart: Customer Segmentation

SmartCart is an unsupervised learning project that groups customers by demographic, purchase, and engagement patterns. The goal is to turn these groups into interpretable customer segments that can inform personalized marketing. It discovers similarities in the data; it does **not** predict whether a specific customer will buy.

## What the notebook does

- Explores 2,240 customer records, checks missing values, and uses a correlation heatmap and visualizations to investigate the data.
- Prepares the data by median-imputing missing income, engineering age, customer tenure, total children, and total spending, simplifying education and household categories, and removing selected outliers and redundant columns. The cleaned dataset contains 2,236 records.
- One-hot encodes education and household categories, standardizes features, and uses three-component PCA to visualize and cluster customers.
- Chooses **four clusters** using the elbow method (with `KneeLocator`) and reviews silhouette scores across candidate cluster counts.
- Compares **K-Means** with **Agglomerative Clustering using Ward linkage**. The notebook selects Agglomerative Clustering because its four groups appear more clearly separated in the 3D PCA visualization, then profiles the groups with feature averages and plots.

## Segment insights and real-world use

The cluster profiles distinguish lower-income/lower-spending customers from higher-income/higher-spending groups, and also reveal differences in household type, purchase channels, web visits, and deal purchasing. These insights could help a retailer:

- Test discounts or product-discovery campaigns for groups with lower spending and more deal purchases.
- Test premium benefits, loyalty rewards, or early access for higher-spending groups.
- Tailor channel and messaging choices to customers' observed shopping patterns.

These are marketing hypotheses, not automated campaign decisions or proof that an offer will change behavior. Validate them with controlled campaign experiments and appropriate privacy safeguards.

## Model comparison and limitations

This is a clustering task, so classification accuracy is not applicable. The notebook compares the algorithms visually on the same three-component PCA representation and chooses Agglomerative Clustering based on the apparent separation; it does not report a quantitative head-to-head clustering score. Although elbow and silhouette methods are used to assess cluster count, the notebook's 3D PCA projection retains only about **45% of the scaled variance**. Validate segment stability and usefulness beyond the visualization before using the segments operationally.

## Run it

The repository contains `SmartCart.ipynb` and `smartcart_customers.csv`. Install the dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn kneed jupyter
```

From this directory, launch Jupyter and open `SmartCart.ipynb`:

```bash
jupyter notebook
```

The notebook currently calculates age using the fixed reference year 2026; update that reference when rerunning the analysis for a different date.
