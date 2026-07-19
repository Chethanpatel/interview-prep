# Chapter 11: Top 25 SQL Interview Questions

> "Practice the classics. Interviewers love the classics." — Adapted

These 25 questions appear in nearly every SQL screen. Each has a clean, correct solution.

### 🔄 Visual: the two ways to solve "Nth highest"

```mermaid
flowchart TD
    Q["Find Nth highest salary"] --> A["Method A: subquery\nWHERE salary < (MAX) N-1 times"]
    Q --> B["Method B: window\nDENSE_RANK() OVER (ORDER BY salary DESC)"]
    B --> C{"Ties allowed?"}
    C -->|Yes| D["Use DENSE_RANK"]
    C -->|No, exact row| E["Use ROW_NUMBER"]
    style A fill:#eef,stroke:#88a
    style B fill:#efe,stroke:#8a8
```

**Read it as**: the window-function method is cleaner and handles ties explicitly; the nested-subquery method shows you understand set logic.

---

### Q1. Second Highest Salary

```sql
SELECT MAX(salary) AS second_highest
FROM employees
WHERE salary < (SELECT MAX(salary) FROM employees);
```
*Alternative (using DENSE_RANK):*
```sql
SELECT salary FROM (
  SELECT salary, DENSE_RANK() OVER (ORDER BY salary DESC) AS rnk
  FROM employees
) t WHERE rnk = 2;
```

### Q2. Nth Highest Salary (parameterized)

```sql
SELECT salary FROM (
  SELECT salary, DENSE_RANK() OVER (ORDER BY salary DESC) AS rnk
  FROM employees
) t WHERE rnk = :N;
```

### Q3. Employees Earning More Than Their Manager

```sql
SELECT e.name AS employee
FROM employees e
JOIN employees m ON e.manager_id = m.emp_id
WHERE e.salary > m.salary;
```

### Q4. Manager with at Least 5 Direct Reports

```sql
SELECT m.name
FROM employees m
JOIN employees e ON e.manager_id = m.emp_id
GROUP BY m.emp_id, m.name
HAVING COUNT(*) >= 5;
```

### Q5. Department with Highest Average Salary

```sql
SELECT dept_id
FROM employees
GROUP BY dept_id
ORDER BY AVG(salary) DESC
LIMIT 1;
```

### Q6. Top 3 Salaries Per Department

```sql
SELECT dept_id, name, salary FROM (
  SELECT dept_id, name, salary,
         ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rn
  FROM employees
) t WHERE rn <= 3;
```
*(Use DENSE_RANK if you want ties included.)*

### Q7. Duplicate Emails (find repeats)

```sql
SELECT email, COUNT(*) AS cnt
FROM users
GROUP BY email
HAVING COUNT(*) > 1;
```

### Q8. Delete Duplicates Keeping One Row

```sql
DELETE FROM users
WHERE id NOT IN (
  SELECT MIN(id) FROM users GROUP BY email
);
```

### Q9. Customers Who Never Order

```sql
SELECT c.name
FROM customers c
LEFT JOIN orders o ON c.id = o.customer_id
WHERE o.id IS NULL;
```

### Q10. Total Sales Per Day (with 0 for missing)

```sql
SELECT d.date, COALESCE(SUM(o.amount), 0) AS total
FROM dates d
LEFT JOIN orders o ON d.date = o.order_date
GROUP BY d.date;
```

### Q11. Running Total of Revenue

```sql
SELECT order_date, amount,
       SUM(amount) OVER (ORDER BY order_date
                         ROWS UNBOUNDED PRECEDING) AS running
FROM orders;
```

### Q12. Consecutive Days With Logins (gaps & islands)

```sql
SELECT user_id, MIN(login_date) AS start_dt, MAX(login_date) AS end_dt
FROM (
  SELECT user_id, login_date,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY login_date) AS rn
  FROM logins
) t
GROUP BY user_id, login_date - rn;  -- equal grp = consecutive
```

### Q13. Percentage of Orders Shipped Late

```sql
SELECT COUNT(*) FILTER (WHERE ship_date > due_date) * 100.0 / COUNT(*)
FROM orders;
```

### Q14. Monthly Active Users (MAU)

```sql
SELECT DATE_TRUNC('month', activity_date) AS month,
       COUNT(DISTINCT user_id) AS mau
FROM activity
GROUP BY 1 ORDER BY 1;
```

### Q15. Highest Grossing Product Per Category

```sql
SELECT * FROM (
  SELECT category, product,
         SUM(revenue) AS rev,
         RANK() OVER (PARTITION BY category ORDER BY SUM(revenue) DESC) AS rnk
  FROM sales GROUP BY category, product
) t WHERE rnk = 1;
```

### Q16. Find All Managers (recursive hierarchy)

```sql
WITH RECURSIVE emp_tree AS (
  SELECT emp_id, name, manager_id, 1 AS level
  FROM employees WHERE manager_id IS NULL
  UNION ALL
  SELECT e.emp_id, e.name, e.manager_id, t.level + 1
  FROM employees e JOIN emp_tree t ON e.manager_id = t.emp_id
)
SELECT * FROM emp_tree;
```

### Q17. Cumulative Distribution (percentile)

```sql
SELECT name, salary,
       CUME_DIST() OVER (ORDER BY salary) AS pct
FROM employees;
```

### Q18. Pivot Sales by Quarter

```sql
SELECT product,
       SUM(CASE WHEN quarter='Q1' THEN amount END) AS q1,
       SUM(CASE WHEN quarter='Q2' THEN amount END) AS q2,
       SUM(CASE WHEN quarter='Q3' THEN amount END) AS q3,
       SUM(CASE WHEN quarter='Q4' THEN amount END) AS q4
FROM sales GROUP BY product;
```

### Q19. Customers With Orders on Consecutive Days

*(See Q12 pattern — island detection.)*

### Q20. Average Order Value Per Customer Tier

```sql
SELECT tier, AVG(order_value) AS aov FROM (
  SELECT o.customer_id,
         SUM(o.amount) AS order_value,
         CASE WHEN SUM(o.amount) > 1000 THEN 'Gold'
              WHEN SUM(o.amount) > 500 THEN 'Silver'
              ELSE 'Bronze' END AS tier
  FROM orders o GROUP BY o.customer_id
) t GROUP BY tier;
```

### Q21. Most Recent Order Per Customer

```sql
SELECT * FROM (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY customer_id
                               ORDER BY order_date DESC) AS rn
  FROM orders
) t WHERE rn = 1;
```

### Q22. Date Difference in Days

```sql
SELECT order_id,
       DATE_PART('day', ship_date - order_date) AS days_to_ship
FROM orders;
```

### Q23. Rows With Missing Values

```sql
SELECT * FROM employees
WHERE email IS NULL OR phone IS NULL;
```

### Q24. Top 1% of Customers by Revenue

```sql
SELECT customer_id FROM (
  SELECT customer_id,
         NTILE(100) OVER (ORDER BY SUM(amount) DESC) AS pctile
  FROM orders GROUP BY customer_id
) t WHERE pctile = 1;
```

### Q25. Compare This Month vs Last Month (MoM growth)

```sql
WITH monthly AS (
  SELECT DATE_TRUNC('month', order_date) AS m,
         SUM(amount) AS rev
  FROM orders GROUP BY 1
)
SELECT m, rev,
       LAG(rev) OVER (ORDER BY m) AS prev_rev,
       (rev - LAG(rev) OVER (ORDER BY m)) / LAG(rev) OVER (ORDER BY m) AS mom_growth
FROM monthly;
```

---

## 🎯 Quick Reference Table

| Pattern | Tool |
|--------|------|
| Nth highest | `DENSE_RANK()` or nested `MAX()` |
| Per-group top N | `ROW_NUMBER() OVER (PARTITION BY ...)` |
| Hierarchy | Self join / recursive CTE |
| Duplicates | `GROUP BY ... HAVING COUNT(*)>1` |
| Missing relations | `LEFT JOIN ... WHERE right IS NULL` |
| Running/moving | Window with `ROWS BETWEEN` |
| MoM / period compare | `LAG()` |

---

*Appendices / extra chapters (Optimization with PuLP, KMeans Clustering) follow in the extended edition.*