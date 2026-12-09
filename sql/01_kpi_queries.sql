-- Q1: Monthly revenue, return rate, month-over-month growth (window function)
WITH m AS (
  SELECT date_trunc('month', date) AS month,
         SUM(revenue) FILTER (WHERE revenue > 0) AS gross,
         SUM(revenue) FILTER (WHERE revenue < 0) AS returns,
         SUM(revenue) AS net
  FROM transactions
  WHERE NOT is_service AND is_valid_price
  GROUP BY 1
)
SELECT month::date                          AS month,
       ROUND(gross::numeric, 2)             AS gross,
       ROUND(net::numeric, 2)               AS net,
       ROUND((-returns / gross * 100)::numeric, 2) AS return_pct,
       ROUND(((net - LAG(net) OVER (ORDER BY month))
              / LAG(net) OVER (ORDER BY month) * 100)::numeric, 2) AS mom_pct
FROM m
ORDER BY month;

-- Q2: Country performance + share of total
SELECT country,
       COUNT(DISTINCT invoice)                          AS orders,
       ROUND(SUM(revenue)::numeric, 2)                  AS net_revenue,
       ROUND((SUM(revenue) / SUM(SUM(revenue)) OVER () * 100)::numeric, 2) AS pct_of_total,
       ROUND((SUM(revenue) / COUNT(DISTINCT invoice))::numeric, 2)         AS revenue_per_order
FROM transactions
WHERE NOT is_service AND is_valid_price
GROUP BY country
ORDER BY net_revenue DESC
LIMIT 10;

-- Q3: Weekday effect (average daily net revenue)
SELECT weekday,
       CASE weekday WHEN 0 THEN 'Mon' WHEN 1 THEN 'Tue' WHEN 2 THEN 'Wed'
                    WHEN 3 THEN 'Thu' WHEN 4 THEN 'Fri' WHEN 5 THEN 'Sat'
                    ELSE 'Sun' END AS day_name,
       COUNT(*)                          AS n_days,
       ROUND(AVG(daily_net)::numeric, 2) AS avg_daily_net
FROM (
  SELECT date, weekday, SUM(revenue) AS daily_net
  FROM transactions
  WHERE NOT is_service AND is_valid_price
  GROUP BY date, weekday
) t
GROUP BY weekday
ORDER BY weekday;

-- Q4: Customer Pareto (do 20% of customers drive most revenue?)
WITH c AS (
  SELECT customer_id, SUM(revenue) AS net
  FROM transactions
  WHERE NOT is_service AND is_valid_price AND customer_id IS NOT NULL
  GROUP BY customer_id
), r AS (
  SELECT customer_id, net,
         NTILE(5) OVER (ORDER BY net DESC) AS quintile
  FROM c
)
SELECT quintile,
       COUNT(*)                         AS customers,
       ROUND(SUM(net)::numeric, 2)      AS net_revenue,
       ROUND((SUM(net) / SUM(SUM(net)) OVER () * 100)::numeric, 2) AS pct_of_total
FROM r
GROUP BY quintile
ORDER BY quintile;