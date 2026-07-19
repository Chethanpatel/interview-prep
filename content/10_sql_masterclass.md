# Chapter 10: The SQL Masterclass — Speak the Language of Data

> "SQL is not going away. It is the lingua franca of data." — Adapted

SQL is the single most-asked skill in data interviews. This chapter builds from joins to window functions with clear examples.

---

## 10.1 The Mental Model of a Query

A SQL query is a **declaration** of what you want, executed in this logical order:

```
FROM → JOIN → WHERE → GROUP BY → HAVING → SELECT → DISTINCT → ORDER BY → LIMIT
```

(Memory: "From WHG SDO L" — From, Where, Group, Having, Select, Distinct, Order, Limit.)

---

## 10.2 Joins — Combining Tables

### 🎯 Intuition First

Two spreadsheets. You want rows matched by a key (e.g., customer_id). A join decides **which mismatches to keep**.

### 📐 Join Types

| Join | Keeps |
|------|-------|
| **INNER** | Only matching rows from both |
| **LEFT (OUTER)** | All left + matched right (NULL if none) |
| **RIGHT** | All right + matched left |
| **FULL OUTER** | All rows from both, NULLs where no match |
| **CROSS** | Every combination (Cartesian) |
| **SELF** | Table joined to itself (hierarchies) |

### 🔑 Venn Diagram Reference

```mermaid
flowchart TD
    L["LEFT table"] --- R["RIGHT table"]
    INNER["INNER JOIN\nonly matching rows"]:::c
    LEFT["LEFT JOIN\nall left + matched right"]:::c
    RIGHT["RIGHT JOIN\nall right + matched left"]:::c
    FULL["FULL OUTER\nall rows from both"]:::c
    classDef c fill:#eef,stroke:#88a
```

```
INNER:      LEFT∩RIGHT
LEFT:       ALL LEFT (incl LEFT\RIGHT)
FULL:       LEFT ∪ RIGHT
```

### 🔑 Basic Syntax

```sql
SELECT e.name, d.dept_name
FROM employees e
INNER JOIN departments d
  ON e.dept_id = d.dept_id;
```

### 🔑 Advanced Join: Self Join (Manager Hierarchy)

Find each employee's manager:

```sql
SELECT e.name AS employee,
       m.name AS manager
FROM employees e
LEFT JOIN employees m
  ON e.manager_id = m.emp_id;
```

### 🔑 Advanced Join: Non-Equi Join (Running/Session)

Find pairs of employees with salary difference < 5000:

```sql
SELECT a.name, b.name, ABS(a.salary - b.salary) AS diff
FROM employees a
JOIN employees b
  ON a.emp_id < b.emp_id
 AND ABS(a.salary - b.salary) < 5000;
```

### 🔑 Anti-Joins (Find Missing)

Employees with no orders:

```sql
SELECT e.name
FROM employees e
LEFT JOIN orders o ON e.emp_id = o.emp_id
WHERE o.emp_id IS NULL;
```

---

## 10.3 GROUP BY & HAVING — Aggregations

### 🎯 Intuition

GROUP BY piles rows into buckets by a column, then runs an aggregate (SUM, COUNT, AVG) per bucket. HAVING filters **after** aggregation (WHERE filters before).

```sql
SELECT dept_id, COUNT(*) AS headcount, AVG(salary) AS avg_sal
FROM employees
WHERE hire_year >= 2020
GROUP BY dept_id
HAVING AVG(salary) > 50000
ORDER BY avg_sal DESC;
```

| Clause | Filters | When |
|--------|---------|------|
| WHERE | Rows | Before grouping |
| HAVING | Groups | After aggregation |

---

## 10.4 Window Functions — The Interview Differentiator

### 🎯 Intuition First

Aggregates (GROUP BY) **collapse** rows. Window functions compute a value **per row** while looking at a *window* of related rows — without collapsing. Perfect for "rank within group", "running total", "previous row value".

### 📐 Syntax

```sql
<function>() OVER (
  PARTITION BY col1
  ORDER BY col2
  ROWS/RANGE BETWEEN ... AND ...
)
```

### 🔑 Ranking Functions

| Function | Behavior | Ties |
|----------|----------|------|
| **ROW_NUMBER()** | 1,2,3,4… | Arbitrary order on ties |
| **RANK()** | 1,2,2,4… | Skips after ties |
| **DENSE_RANK()** | 1,2,2,3… | No skip |
| **NTILE(n)** | Bucket rows into n groups | Balanced |

```sql
SELECT name, salary,
       RANK() OVER (ORDER BY salary DESC) AS rnk,
       DENSE_RANK() OVER (ORDER BY salary DESC) AS drnk,
       ROW_NUMBER() OVER (ORDER BY salary DESC) AS rn
FROM employees;
```

### 🔑 Offset Functions: LAG / LEAD

```sql
SELECT order_date,
       amount,
       LAG(amount, 1) OVER (ORDER BY order_date) AS prev_amt,
       LEAD(amount, 1) OVER (ORDER BY order_date) AS next_amt
FROM orders;
```

### 🔑 Aggregate Window Functions

```sql
SELECT dept_id, name, salary,
       SUM(salary) OVER (PARTITION BY dept_id) AS dept_total,
       AVG(salary) OVER (PARTITION BY dept_id) AS dept_avg,
       salary - AVG(salary) OVER (PARTITION BY dept_id) AS diff_from_avg
FROM employees;
```

### 🔑 Running Total & Frames

```sql
SELECT order_date, amount,
       SUM(amount) OVER (
         ORDER BY order_date
         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ) AS running_total
FROM orders;
```

| Frame | Meaning |
|-------|---------|
| `UNBOUNDED PRECEDING` | From first row |
| `CURRENT ROW` | Up to current |
| `1 PRECEDING` | One row before |
| `BETWEEN 1 PRECEDING AND 1 FOLLOWING` | Sliding 3-row window |

---

## 10.5 CTEs — Common Table Expressions

### 🎯 Intuition

A CTE is a **named temporary result** you can reference in the query — like a variable for a subquery. Makes complex logic readable.

```sql
WITH high_earners AS (
  SELECT * FROM employees WHERE salary > 80000
)
SELECT dept_id, COUNT(*) 
FROM high_earners
GROUP BY dept_id;
```

### 🔑 Recursive CTE (Hierarchy Walk)

List all subordinates under a manager:

```sql
WITH RECURSIVE emp_tree AS (
  SELECT emp_id, name, manager_id
  FROM employees
  WHERE manager_id IS NULL          -- top boss
  UNION ALL
  SELECT e.emp_id, e.name, e.manager_id
  FROM employees e
  JOIN emp_tree t ON e.manager_id = t.emp_id
)
SELECT * FROM emp_tree;
```

---

## 10.6 Set Operations & Other Essentials

| Op | Meaning |
|----|---------|
| **UNION** | Distinct rows from both |
| **UNION ALL** | All rows (keeps dupes, faster) |
| **INTERSECT** | Rows in both |
| **EXCEPT/MINUS** | Rows in first not second |

**CASE** (inline if-else):
```sql
SELECT name,
       CASE WHEN salary > 80000 THEN 'High'
            WHEN salary > 50000 THEN 'Mid'
            ELSE 'Low' END AS band
FROM employees;
```

---

## 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "WHERE vs HAVING?" | WHERE filters rows pre-group; HAVING filters groups post-agg |
| "ROW_NUMBER vs RANK?" | ROW_NUMBER unique; RANK skips after ties |
| "Window vs GROUP BY?" | Window keeps rows; GROUP BY collapses |
| "Self join use?" | Hierarchies (manager/employee), comparisons |
| "Index helps?" | Speeds WHERE/JOIN/ORDER BY on indexed cols |

---

## 🎯 Practice Problems

1. Top 3 salaries per department?
   - *Answer*: `DENSE_RANK()/ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC)` then filter ≤3.

2. Running total of sales by date?
   - *Answer*: `SUM(amount) OVER (ORDER BY date ROWS UNBOUNDED PRECEDING)` 

3. Employees earning more than their manager?
   - *Answer*: Self join `ON e.manager_id = m.emp_id WHERE e.salary > m.salary`.

---

*Next: **Chapter 11: Top 25 SQL Interview Questions** (2nd highest salary, manager/employee, Nth highest, duplicates, date-time).*