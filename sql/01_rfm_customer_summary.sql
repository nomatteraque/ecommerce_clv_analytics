-- SQL Query 1: Customer RFM (Recency, Frequency, Monetary) Aggregations
-- Computes customer-level recency days, order count, total spend, and average basket value.

SELECT 
    "Customer ID",
    DATE_DIFF('day', MAX(InvoiceDate), CAST('2011-09-01' AS TIMESTAMP)) AS recency_days,
    COUNT(DISTINCT Invoice) AS frequency_orders,
    ROUND(SUM(TotalSpend), 2) AS monetary_spend,
    ROUND(SUM(TotalSpend) / COUNT(DISTINCT Invoice), 2) AS avg_basket_value
FROM df_obs
GROUP BY "Customer ID"
ORDER BY monetary_spend DESC;
