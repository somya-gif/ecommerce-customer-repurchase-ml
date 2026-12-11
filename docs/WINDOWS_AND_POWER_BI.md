# Windows setup and Power BI

## Local warehouse

1. Install Python 3.12 and PostgreSQL 17 or newer using the vendors' Windows distributions. pgAdmin is included in the EDB distribution. Initialize PostgreSQL on localhost, with port 5432 and password authentication.
2. Run `START_WINDOWS.bat` from the repository root to create the virtual environment, fetch UCI Online Retail II, and build the model outputs.
3. Create the database `retention_lens` owned by a PostgreSQL login named `retention_etl`. Create a separate login named `retention_report` and allow it to connect to the database. Set both passwords locally using pgAdmin or psql's `\password` command. Keep them out of scripts, Power Query, source control, and environment files tracked by Git.
4. Configure a [libpq password file](https://www.postgresql.org/docs/current/libpq-pgpass.html) for `retention_etl`. Set `PGPASSFILE` to its path. `RUN_ETL.ps1` also recognizes a project-local `.local/pgpass.conf`. Set `PGHOST`, `PGPORT`, `PGDATABASE`, or `PGUSER` only when overriding the Windows runner defaults.
5. Run `./RUN_ETL.ps1 -LoadOnly` to load existing outputs, or `./RUN_ETL.ps1` to train, score, and load in one command.
6. Connect as the database owner and grant the report login read access.

```sql
GRANT USAGE ON SCHEMA retention TO retention_report;
GRANT SELECT ON ALL TABLES IN SCHEMA retention TO retention_report;
ALTER DEFAULT PRIVILEGES IN SCHEMA retention
    GRANT SELECT ON TABLES TO retention_report;
```

The date and customer dimensions join to the sales and prediction facts. The segment dimension joins to the forecast fact. The cohort tables retain their monthly grain. PostgreSQL foreign keys and the loader's transaction protect published data during a failed refresh.

## Open the Power BI report

Open `powerbi/Retention Lens.pbip` in a current Power BI Desktop release. Use the `PgServer` and `PgDatabase` Power Query parameters to change the source. Refresh the import with the `retention_report` database login when prompted. Set the local source to the privacy level appropriate for your machine and account.

| Page | Questions it answers |
| --- | --- |
| Retention Lens 2.0 | How do gross sales, credits, and net invoiced sales change over time? |
| Customer opportunity | Which customers and behavioral segments have the highest 180-day model forecasts? |
| Customer retention | How often do active customers return, and how does retention change by acquisition cohort? |
| Model validation | How accurate was the 180-day model on held-out customers, and how does it compare with baselines? |

The project stores Power Query in the TMDL table partitions and DAX measures in the semantic model. PostgreSQL credentials are configured in Power BI Desktop and Service independently.

## Deploy to Power BI Service

Refresh in Desktop, sign in with your Microsoft account, and publish the report and semantic model to the intended workspace. A private workspace is appropriate for initial validation. Verify the report pages and dataset status in Power BI Service.

For automatic refresh while PostgreSQL is local, configure an on-premises data gateway on a machine that can reach the local database. The gateway's PostgreSQL endpoint and database name must match the Power Query parameters. Store only the report role's credentials in the gateway connection. Until a gateway is connected, the published import represents the data from the latest successful Desktop refresh and publish.

When moving to cloud PostgreSQL later, update the same parameters, configure the corresponding Power BI connection and scheduled refresh, and verify one on-demand refresh.
