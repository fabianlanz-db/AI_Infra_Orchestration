# Publishing skills as Unity Catalog functions

A skill that runs behind HTTP (Model Serving, a Databricks App, or an external service) becomes a
governed tool for every client once it is a UC function: an MCP tool on the UC functions endpoint,
an `agent.toml` tool for Agent Bricks, and a function in SQL, notebooks and Genie.

`framework.uc_publish` generates a SQL function whose body calls the service through a **UC HTTP
connection**:

```sql
CREATE OR REPLACE FUNCTION `main`.`agents`.`order_status`(
  `query` STRING COMMENT 'Order ID',
  `top_k` INT DEFAULT 3
)
RETURNS STRING
COMMENT 'Look up an order\'s status'
RETURN http_request(
  conn => 'skills_api', method => 'POST', path => '/order-status',
  headers => map('Content-Type', 'application/json'),
  json => to_json(named_struct('query', `query`, 'parameters', named_struct('top_k', `top_k`)))
).text
```

The connection holds the host and the credential (bearer token from a secret, OAuth M2M, or per-user
OAuth), so the function body contains no token, and access is two grants: `USE CONNECTION` on the
connection and `EXECUTE` on the function.

```python
from framework.uc_publish import binding_from_definition, publish_skill

binding = binding_from_definition(skill.definition, catalog="main", schema="agents",
                                  connection="skills_api", path="/order-status")
publish_skill(binding, WorkspaceClient(), warehouse_id="<id>")   # -> "main.agents.order_status"
```

`payload_style="serving"` wraps the body as `dataframe_records` for Model Serving custom models.
Creating the connection needs `CREATE CONNECTION` on the metastore, usually a platform team task:

```sql
CREATE CONNECTION skills_api TYPE HTTP
OPTIONS (host 'https://<host>', port '443', base_path '/api', bearer_token secret('<scope>', '<key>'));
```
