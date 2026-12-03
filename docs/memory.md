# Agent memory in Lakebase

Lakebase Autoscaling (serverless Postgres with pgvector, scale to zero, branching) holds agent
state next to the rest of your data. The bundle creates the project (`resources/backend.yml`).

## Two kinds of memory

| | Short-term: checkpoints | Long-term: facts about a user |
|---|---|---|
| What | Full graph state per conversation thread | Preferences, responsibilities, findings |
| Lifetime | One conversation (and its paused approvals) | Across conversations |
| API | `memory.checkpointer()` / `async_checkpointer()` | `memory.LongTermMemory` on `long_term_store()` / `async_long_term_store()` |
| Postgres schema | `agent_checkpoints` | `agent_memory` (table `store`, pgvector index) |
| Agent Bricks alternative | Managed Session Store (`agentbricks sessions bind`) | Managed Memory Store (`agentbricks memory bind`) |

Use the managed stores when you run on Agent Bricks and do not need the rows in your own project.
Use this module when you want the memory in your project (for audit, analysis, or other apps), or
when the runtime is not Agent Bricks.

## How long-term memory stays clean

`LongTermMemory.save` searches for the closest existing fact first:

* similarity 0.97 or more: the same fact, updated in place instead of duplicated,
* 0.85 to 0.97: a similar fact; the new one is saved and the agent is told about the old one so it
  can call `forget` if the new fact replaces it,
* below 0.85: a new fact.

`forget` deletes the best match only above 0.8. Only the `fact` text is embedded; embedding the whole
JSON value lowers the score of an identical fact to about 0.74. These thresholds were measured on
`databricks-gte-large-en`; re-measure if you change the embedding model.

`memory_tools(memory)` turns this into `remember`, `recall` and `forget` tools whose closures hold the
actor, so the model never sees or chooses whose memory it reads.

## Identity

Store memory under `actor_key(identity, salt=<app name>)`, a salted SHA-256 of the user's email or
principal ID. The table then holds no email addresses, and the same person has unrelated keys in
different agents. Take the identity from a trusted source (the `X-Forwarded-Email` header of a
Databricks App, the authenticated principal of your API), never from the request body alone.

## Access

Connections use short-lived OAuth credentials minted by the SDK (`databricks_ai_bridge.lakebase`),
so there is no database password. A Databricks App gets a Postgres role through its `postgres`
resource (`resources/app.yml`). Whoever creates a schema owns it: if a developer or CI created the
agent schemas first, run `framework.grants.grant_lakebase_schemas(pool, role, schemas)` as the owner
(`make app-grants` does this for the showcase app).

## Check, validate, analyse

* In the showcase app, the Memory panel lists the signed-in user's facts and shows the SQL to inspect
  them in the Lakebase SQL editor (`memory.inspect_sql(actor)`).
* Across users, in SQL:

  ```sql
  SELECT prefix, count(*) AS facts, count(*) - count(DISTINCT value->>'fact') AS duplicates,
         max(updated_at) AS last_saved
  FROM agent_memory.store GROUP BY prefix ORDER BY facts DESC LIMIT 100;
  ```

* In traces, the `remember`, `recall` and `forget` tool spans show when and why memory changed.
