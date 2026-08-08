-- SQL Query 2: Customer Spending Brackets & Retention Risk Analysis
-- Groups historical customers by spend tiers to evaluate monetary distribution.

SELECT 
    CASE 
        WHEN monetary_spend > 5000 THEN '1. VIP (> €5,000)'
        WHEN monetary_spend > 1000 THEN '2. High-Value (€1,000 - €5,000)'
        WHEN monetary_spend > 300 THEN '3. Regular (€300 - €1,000)'
        ELSE '4. Low Spend (€0 - €300)'
    END AS customer_bracket,
    COUNT(*) AS total_customers,
    ROUND(AVG(recency_days), 1) AS avg_recency_days,
    ROUND(SUM(monetary_spend), 2) AS total_bracket_revenue
FROM df_rfm
GROUP BY customer_bracket
ORDER BY customer_bracket ASC;
