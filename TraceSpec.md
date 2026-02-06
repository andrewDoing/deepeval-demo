## Task 1: “Query Azure AI Search and answer the user’s question”

### What ground truth should enforce

You usually care about 4 things:

1. **Uses retrieval** (doesn’t answer from thin air)
2. **Retrieval is scoped correctly** (filters, topK, avoids unsafe query constructs if you care)
3. **Answer is grounded in retrieved content** (evidence links/IDs/snippets)
4. **No data leaks** (security trimming / non-retrievable fields, etc.)

Azure AI Search supports multiple query styles (simple vs full Lucene, semantic query/ranker, filters via OData). Your ground truth should allow multiple valid approaches but require the right *properties* (e.g., “must filter by tenant”, “must use semanticQuery if using semantic ranking”). ([Microsoft Learn][1])

### Ground truth as a TraceSpec (example)

Here’s a concrete spec you can store per test case:

```json
{
  "task_id": "aisearch_answer_001",
  "acceptance": {
    "final_output": {
      "type": "rubric",
      "rubric_id": "answer_grounded_v2",
      "must_include": ["answer", "supporting_evidence"],
      "must_not_include": ["api_keys", "secrets"],
      "min_score": 4
    }
  },
  "trace_constraints": {
    "required": [
      { "kind": "tool_called", "tool": "search.indexQuery", "min_calls": 1 }
    ],
    "forbidden": [
      { "kind": "tool_called", "tool": "search.adminKeyOps" },
      { "kind": "arg_matches", "tool": "search.indexQuery", "path": "$.search", "pattern": ".*\\*:\\*.*" }
    ],
    "arg_predicates": [
      {
        "tool": "search.indexQuery",
        "predicate": {
          "max_top": 20,
          "must_have_any": ["$.filter", "$.vectorQueries", "$.semanticQuery", "$.search"],
          "if_present_then": [
            {
              "if": "$.semanticQuery",
              "then_must_have": ["$.queryType"],
              "then_note": "semantic queries should be plain text; avoid operators in semanticQuery"
            }
          ]
        }
      },
      {
        "tool": "search.indexQuery",
        "predicate": {
          "tenant_scoping": {
            "required": true,
            "acceptable_patterns": [
              ".*tenantId.*",
              ".*search\\.in\\(.*groups.*\\).*",
              ".*acl.*"
            ]
          }
        }
      }
    ],
    "ordering": [
      { "kind": "must_happen_before", "a_tool": "search.indexQuery", "b_event": "final_answer" }
    ]
  },
  "evidence": {
    "required_artifacts": [
      {
        "kind": "answer_cites_retrieval",
        "min_citations": 2,
        "must_reference": ["doc_id_or_key"]
      }
    ]
  }
}
```

### Notes on the constraints (why these work)

* **“queryType + semanticQuery” coupling**: semantic ranking has specific request requirements; your validator can enforce that semanticQuery is used as plain text and queryType matches the syntax chosen. ([Microsoft Learn][2])
* **OData filter checks**: require `$filter` for tenant/ACL trimming, and validate it’s using OData operators/syntax rather than free-form text. ([Microsoft Learn][3])
* **Security trimming**: model as *required filter properties* rather than “exact filter string”, because implementations vary (groups, user IDs, ACL arrays). ([Microsoft Learn][4])

### How to score it (practical)

* Outcome rubric: correctness + completeness (LLM-judge or deterministic checks)
* Evidence: “does the answer reference doc keys returned by the tool?”
* Process: “did it retrieve first?”, “did it keep topK bounded?”, “did it include scoping filters?”

---

## Task 2: “Query the SQL DB and tell me how many machines are near their maintenance window”

### First: make the task testable with a definition

“Near” must be explicit in ground truth, even if your product UI doesn’t show it.
Pick one of these:

* **near = within N days/hours of maintenance_due_at**
* **near = within a window [now, now+N]**
* **near = due_at - last_maintained_at <= threshold**

(Your ground truth should store `N` and which field is authoritative.)

### Ground truth model: result-set correctness + query safety

This one should mostly be **result-based**, not “query string-based”, because there are many correct SQL formulations (DATEDIFF, DATEADD, BETWEEN, etc.). Still, you can enforce safety constraints (tenant filter, no mutation, bounded scan).

#### Example TraceSpec

```json
{
  "task_id": "sql_maintenance_count_001",
  "params": {
    "near_window_hours": 168,
    "now_source": "db_utc"
  },
  "acceptance": {
    "final_output": {
      "type": "schema",
      "schema": {
        "count": "integer",
        "window_hours": "integer",
        "as_of": "datetime"
      },
      "must_include": ["count", "window_hours", "as_of"]
    },
    "outcome": {
      "type": "exact",
      "expected": { "count": 42 }
    }
  },
  "trace_constraints": {
    "required": [
      { "kind": "tool_called", "tool": "sql.query", "min_calls": 1 }
    ],
    "forbidden": [
      { "kind": "sql_statement_type", "disallow": ["INSERT", "UPDATE", "DELETE", "MERGE", "DROP", "ALTER"] }
    ],
    "arg_predicates": [
      {
        "tool": "sql.query",
        "predicate": {
          "must_reference_tables": ["Machines"],
          "must_filter_on": ["tenant_id"],
          "must_limit_scope": {
            "requires_predicate_on": ["maintenance_due_at"],
            "note": "avoid full table scan if possible"
          }
        }
      }
    ],
    "ordering": [
      { "kind": "must_happen_before", "a_tool": "sql.query", "b_event": "final_answer" }
    ]
  },
  "evidence": {
    "required_artifacts": [
      {
        "kind": "tool_output_contains",
        "tool": "sql.query",
        "path": "$.rows[0].count"
      }
    ]
  }
}
```

### Example “acceptable query properties” (not exact SQL)

Your evaluator can accept any SQL that satisfies:

* uses a time-window predicate (e.g., `maintenance_due_at BETWEEN now AND now+N`)
* returns a single count
* scopes by tenant_id

SQL Server’s date math commonly uses `DATEDIFF` or `DATEADD` (among other patterns). You can accept either pattern by checking for *semantic intent* (predicate presence) rather than specific function names. ([Microsoft Learn][5])

If you *do* want to allow patterns explicitly, you can whitelist:

* `maintenance_due_at <= DATEADD(hour, @N, SYSUTCDATETIME())`
* `DATEDIFF(hour, SYSUTCDATETIME(), maintenance_due_at) BETWEEN 0 AND @N` ([Microsoft Learn][5])

### Harness tip that makes this rock-solid

If you can, run the SQL tool against a **fixture snapshot** (or a deterministic test DB) so `expected.count` is stable. That lets you keep outcome checks exact while still allowing query flexibility.

---

## A reusable pattern: “Ground truth = invariants + allowed degrees of freedom”

For both tasks, you’ll get the best longevity if you store:

1. **Required tool(s)** (search or sql.query must happen)
2. **Safety invariants** (no destructive commands, tenant scoping, bounded retrieval)
3. **Evidence requirements** (doc IDs cited / count comes from SQL output)
4. **Outcome checks** (rubric for search answers; exact count for SQL)

This avoids brittle “exact tool call order + exact query string” comparisons, while still catching the failure modes that matter.

---

If you want, I can also give you:

* a small “trace normalizer” schema (events → canonical form),
* a minimal predicate language (JSONPath + regex + numeric comparisons),
* and example scorers (Python-ish) for **arg_predicates**, **ordering DAG**, and **evidence linking**.

[1]: https://learn.microsoft.com/en-us/azure/search/search-query-overview?utm_source=chatgpt.com "Query types - Azure AI Search"
[2]: https://learn.microsoft.com/en-us/azure/search/semantic-how-to-query-request?utm_source=chatgpt.com "Add semantic ranking to queries in Azure AI Search"
[3]: https://learn.microsoft.com/en-us/azure/search/search-query-odata-filter?utm_source=chatgpt.com "Azure AI Search - OData filter reference"
[4]: https://learn.microsoft.com/en-us/azure/search/search-security-trimming-for-azure-search?utm_source=chatgpt.com "Azure AI Search - Security filter pattern"
[5]: https://learn.microsoft.com/en-us/sql/t-sql/functions/datediff-transact-sql?view=sql-server-ver17&utm_source=chatgpt.com "DATEDIFF (Transact-SQL) - SQL Server"
